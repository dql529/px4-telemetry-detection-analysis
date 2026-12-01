#!/usr/bin/env python3
"""Compare Study I calibration methods and attack mixtures on held-out batches."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.05
N_BOOT = 5000
FAMILIES = ("net_noatksrc", "ekf", "dt_norate", "ekf_plus_dt_norate", "net_full")


def load_data(features: Path) -> dict[str, np.ndarray]:
    with np.load(features, allow_pickle=False) as d:
        return {k: d[k] for k in d.files}


def get_X(d, fam):
    if fam == "net_noatksrc":
        return d["net"][:, :5]
    if fam == "net_full":
        return d["net"]
    if fam == "ekf":
        return d["ekf"]
    if fam == "dt_norate":
        return d["dt"][:, :5]
    if fam == "ekf_plus_dt_norate":
        return np.column_stack((d["ekf"], d["dt"][:, :5]))
    raise KeyError(fam)


def make_clf(name):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=0))
    if name == "RF_default":
        return RandomForestClassifier(n_estimators=200, class_weight="balanced", random_state=0, n_jobs=1)
    if name == "RF_d6":
        return RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=0, n_jobs=1)
    if name == "HGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, random_state=0)
    raise KeyError(name)


def score_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)[:, 1]
    return clf.decision_function(X)


def eval_family(X, y, batches, roles, clf_name, mask=None):
    if mask is not None:
        X, y, batches, roles = X[mask], y[mask], batches[mask], roles[mask]
    uniq_b = sorted(np.unique(batches).tolist())
    n = len(y)
    oof_scores = np.full(n, np.nan)
    pred_insample = np.zeros(n, dtype=bool)
    pred_innercv = np.zeros(n, dtype=bool)
    for tb in uniq_b:
        te = batches == tb
        tr = ~te
        clf = make_clf(clf_name).fit(X[tr], y[tr])
        s_tr = score_of(clf, X[tr])
        s_te = score_of(clf, X[te])
        oof_scores[te] = s_te

        # In-sample threshold (matching Study I replicate_from_protocol: >= linear quantile)
        thr_in = float(np.quantile(s_tr[y[tr] == 0], 1.0 - ALPHA, method="linear"))
        pred_insample[te] = s_te >= thr_in

        # Inner LOBO calibration on training batches (strict > with 'higher' quantile, matching Study II posthoc)
        inner_b = [b for b in uniq_b if b != tb]
        inner_oof = np.full(tr.sum(), np.nan)
        X_tr, y_tr, b_tr = X[tr], y[tr], batches[tr]
        for ib in inner_b:
            ite = b_tr == ib
            itr = ~ite
            iclf = make_clf(clf_name).fit(X_tr[itr], y_tr[itr])
            inner_oof[ite] = score_of(iclf, X_tr[ite])
        thr_cv = float(np.quantile(inner_oof[y_tr == 0], 1.0 - ALPHA, method="higher"))
        pred_innercv[te] = s_te > thr_cv

    # Pooled ROC (interpolated at 5% FPR on inject-pos vs all neg, and all-pos vs all neg)
    inj_mask = (y == 1) & (roles == "inject")
    neg_mask = y == 0
    sub = inj_mask | neg_mask
    fpr, tpr, _ = roc_curve(inj_mask[sub].astype(int), oof_scores[sub])
    pooled_tpr = float(np.interp(ALPHA, fpr, tpr))
    auc_inj = float(roc_auc_score(inj_mask[sub].astype(int), oof_scores[sub]))

    def summarize(preds):
        per_b_tpr = []
        per_b_far = []
        for b in uniq_b:
            bm = batches == b
            im = bm & inj_mask
            nm = bm & neg_mask
            per_b_tpr.append(float(preds[im].mean()))
            per_b_far.append(float(preds[nm].mean()))
        return {
            "inject_tpr": float(np.mean(per_b_tpr)),
            "test_far": float(np.mean(per_b_far)),
            "fp": int(preds[neg_mask].sum()),
            "n_neg": int(neg_mask.sum()),
            "tp_inj": int(preds[inj_mask].sum()),
            "n_inj": int(inj_mask.sum()),
            "per_batch_tpr": per_b_tpr,
            "per_batch_far": per_b_far,
        }

    return {
        "auc_inject_vs_neg": auc_inj,
        "pooled_roc_tpr_at_5pct": pooled_tpr,
        "insample": summarize(pred_insample),
        "innercv": summarize(pred_innercv),
    }


def paired_boot(resA, resB, key):
    rng = np.random.default_rng(0)
    a = np.array(resA[key]["per_batch_tpr"])
    b = np.array(resB[key]["per_batch_tpr"])
    d = a - b
    draws = rng.choice(d, size=(N_BOOT, len(d)), replace=True).mean(axis=1)
    return {
        "mean_delta": float(d.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "per_batch_delta": [float(x) for x in d],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--features", type=Path, required=True, help="Study I features_w2.npz")
    parser.add_argument("--reference", type=Path, required=True, help="Study I replication_results.json")
    parser.add_argument("--output", type=Path, default=Path("reproduced/study1_calib_audit.json"), help="Output JSON")
    args = parser.parse_args()
    try:
        d = load_data(args.features)
        ref = json.loads(args.reference.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    y, batches, roles = d["y"], d["batch"], d["role"]

    out = {"full_mix": {}, "inject_only_mix": {}}

    print("=== STUDY I FULL MIX (benign + dos + replay + inject, N=952) ===")
    for clf_name in ("LR", "RF_default", "RF_d6", "HGB"):
        out["full_mix"][clf_name] = {}
        print(f"\n--- Classifier: {clf_name} ---")
        print(f"{'Family':20s} | {'AUC':6s} | {'PooledTPR':9s} | {'InSamp TPR (FAR)':18s} | {'InnerCV TPR (FAR)':18s}")
        for fam in FAMILIES:
            r = eval_family(get_X(d, fam), y, batches, roles, clf_name)
            out["full_mix"][clf_name][fam] = r
            ins, cv = r["insample"], r["innercv"]
            print(f"{fam:20s} | {r['auc_inject_vs_neg']:.4f} | {r['pooled_roc_tpr_at_5pct']:9.4f} | "
                  f"{ins['inject_tpr']:.4f} ({ins['test_far']:.4f})   | {cv['inject_tpr']:.4f} ({cv['test_far']:.4f})")
        # Paired contrast A vs B
        for key in ("insample", "innercv"):
            pb = paired_boot(out["full_mix"][clf_name]["ekf_plus_dt_norate"],
                             out["full_mix"][clf_name]["net_noatksrc"], key)
            out["full_mix"][clf_name][f"delta_A_minus_B_{key}"] = pb
            print(f"  Delta(A-B) [{key:8s}]: {pb['mean_delta']:+.4f}  95% CI [{pb['ci95'][0]:+.4f}, {pb['ci95'][1]:+.4f}]")

    # Sanity check vs replication_results.json
    lr_a = out["full_mix"]["LR"]["ekf_plus_dt_norate"]["insample"]["inject_tpr"]
    ref_a = ref["families"]["ekf_plus_dt_norate"]["at_far"]["0.05"]["mean_tpr_by_attack"]["inject"]
    print(f"\n[Sanity] LR A insample TPR={lr_a:.6f} vs ref={ref_a:.6f} (diff={abs(lr_a-ref_a):.2e})")

    # Inject-only mix (exclude dos and replay flights entirely)
    inj_only_mask = np.isin(roles, ["benign_a", "benign_b", "inject"])
    print(f"\n=== STUDY I INJECT-ONLY MIX (benign_a, benign_b, inject; N={inj_only_mask.sum()}) ===")
    for clf_name in ("LR", "RF_d6", "HGB"):
        out["inject_only_mix"][clf_name] = {}
        print(f"\n--- Classifier: {clf_name} (inject-only) ---")
        for fam in ("net_noatksrc", "ekf_plus_dt_norate", "net_full"):
            r = eval_family(get_X(d, fam), y, batches, roles, clf_name, mask=inj_only_mask)
            out["inject_only_mix"][clf_name][fam] = r
            ins, cv = r["insample"], r["innercv"]
            print(f"{fam:20s} | AUC={r['auc_inject_vs_neg']:.4f} | Pooled={r['pooled_roc_tpr_at_5pct']:.4f} | "
                  f"InS={ins['inject_tpr']:.4f} (FAR={ins['test_far']:.4f}) | CV={cv['inject_tpr']:.4f} (FAR={cv['test_far']:.4f})")
        pb = paired_boot(out["inject_only_mix"][clf_name]["ekf_plus_dt_norate"],
                         out["inject_only_mix"][clf_name]["net_noatksrc"], "innercv")
        out["inject_only_mix"][clf_name]["delta_A_minus_B_innercv"] = pb
        print(f"  Delta(A-B) [innercv ]: {pb['mean_delta']:+.4f}  95% CI [{pb['ci95'][0]:+.4f}, {pb['ci95'][1]:+.4f}]")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
