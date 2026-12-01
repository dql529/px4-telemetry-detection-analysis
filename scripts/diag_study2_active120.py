#!/usr/bin/env python3
"""Evaluate Study II in [30, 120) s using held-out batches and paired batch bootstraps."""
from __future__ import annotations
import argparse
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.05
N_BOOT = 5000
LEVEL_IDX = list(range(28, 34))
ARMS = ("A1", "A2", "A3", "A4", "A5", "A6", "A7", "A11", "A12", "A13")


def make_clf(name: str):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))
    if name == "HGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, random_state=0)
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=0, n_jobs=1)
    raise KeyError(name)


def center_levels(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray):
    Xtr = Xtr.copy()
    Xte = Xte.copy()
    ben = Xtr[ytr == 0][:, LEVEL_IDX]
    med = np.median(ben, axis=0) if len(ben) else np.zeros(len(LEVEL_IDX))
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr[:, LEVEL_IDX] -= med
    Xte[:, LEVEL_IDX] -= med
    return Xtr, Xte


def run_lobo(X: np.ndarray, y: np.ndarray, batches: np.ndarray, clf_name: str, do_center: bool):
    uniq_b = sorted(np.unique(batches).tolist())
    n = len(y)
    oof = np.full(n, np.nan)
    pred_cv = np.zeros(n, dtype=bool)
    pred_in = np.zeros(n, dtype=bool)
    for tb in uniq_b:
        te = batches == tb
        tr = ~te
        Xtr, Xte = (center_levels(X[tr], y[tr], X[te]) if do_center else (X[tr], X[te]))
        clf = make_clf(clf_name).fit(Xtr, y[tr])
        s_tr = clf.predict_proba(Xtr)[:, 1]
        s_te = clf.predict_proba(Xte)[:, 1]
        oof[te] = s_te
        thr_in = float(np.quantile(s_tr[y[tr] == 0], 1.0 - ALPHA, method="higher"))
        pred_in[te] = s_te > thr_in

        b_tr, y_tr, X_tr_raw = batches[tr], y[tr], X[tr]
        inner_oof = np.full(tr.sum(), np.nan)
        for ib in [b for b in uniq_b if b != tb]:
            ite = b_tr == ib
            itr = ~ite
            iXtr, iXte = (center_levels(X_tr_raw[itr], y_tr[itr], X_tr_raw[ite])
                          if do_center else (X_tr_raw[itr], X_tr_raw[ite]))
            iclf = make_clf(clf_name).fit(iXtr, y_tr[itr])
            inner_oof[ite] = iclf.predict_proba(iXte)[:, 1]
        thr_cv = float(np.quantile(inner_oof[y_tr == 0], 1.0 - ALPHA, method="higher"))
        pred_cv[te] = s_te > thr_cv

    fpr, tpr, _ = roc_curve(y, oof)
    return {
        "auc": float(roc_auc_score(y, oof)),
        "tpr_at_5pct_far": float(np.interp(ALPHA, fpr, tpr)),
        "in_tpr": float(pred_in[y == 1].mean()),
        "in_far": float(pred_in[y == 0].mean()),
        "cv_tpr": float(pred_cv[y == 1].mean()),
        "cv_far": float(pred_cv[y == 0].mean()),
        "pred_cv": pred_cv,
    }


def paired_boot(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, batches: np.ndarray):
    uniq_b = sorted(np.unique(batches).tolist())
    pos_a, pos_b, pos_n = [], [], []
    for b in uniq_b:
        m = (batches == b) & (y == 1)
        pos_a.append(int(pred_a[m].sum()))
        pos_b.append(int(pred_b[m].sum()))
        pos_n.append(int(m.sum()))
    pos_a = np.asarray(pos_a, float)
    pos_b = np.asarray(pos_b, float)
    pos_n = np.asarray(pos_n, float)
    rng = np.random.default_rng(0)
    idx = rng.integers(0, len(uniq_b), size=(N_BOOT, len(uniq_b)))
    d = (pos_a[idx].sum(axis=1) - pos_b[idx].sum(axis=1)) / np.maximum(pos_n[idx].sum(axis=1), 1.0)
    return {
        "point": float((pos_a.sum() - pos_b.sum()) / pos_n.sum()),
        "q025": float(np.quantile(d, 0.025)),
        "q975": float(np.quantile(d, 0.975)),
        "q05": float(np.quantile(d, 0.05)),
        "q95": float(np.quantile(d, 0.95)),
    }


def _eval_arm(args):
    arm, X_net, X_comb, X_ulog, y, b = args
    res = {}
    for clf_name in ("LR", "HGB", "RF"):
        rn = run_lobo(X_net, y, b, clf_name, do_center=True)
        rc = run_lobo(X_comb, y, b, clf_name, do_center=True)
        ru = run_lobo(X_ulog, y, b, clf_name, do_center=False)
        pn = rn.pop("pred_cv")
        pc = rc.pop("pred_cv")
        pu = ru.pop("pred_cv")
        res[clf_name] = {
            "T1_net35": rn,
            "T2_pcap127": rc,
            "T3_ulog21": ru,
            "delta_T2_minus_T1": paired_boot(pc, pn, y, b),
            "delta_T3_minus_T1": paired_boot(pu, pn, y, b),
        }
    return arm, res


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--features", type=Path, help="NPZ containing the eight Study II s2_* arrays")
    inputs.add_argument("--s2-dir", type=Path, help="Directory containing colab_bundle_s123_hassler.npz")
    parser.add_argument("--output", type=Path, default=Path("reproduced/study2_active120_audit.json"), help="Output JSON")
    args = parser.parse_args()
    bundle = args.features if args.features is not None else args.s2_dir / "colab_bundle_s123_hassler.npz"
    if not bundle.is_file():
        parser.error(f"feature archive does not exist: {bundle}")
    with np.load(bundle, allow_pickle=False) as d:
        s2_net = d["s2_net"].astype(float)
        s2_comb = np.hstack([d["s2_net"], d["s2_phys"]]).astype(float)
        s2_ulog = d["s2_ulog"].astype(float)
        s2_y = d["s2_y"]
        s2_b = d["s2_batch"]
        s2_arm = d["s2_arm"]
        s2_cond = d["s2_cond"]
        s2_widx = d["s2_widx"]

    tasks = []
    for arm in ARMS:
        m = (s2_widx >= 15) & (s2_widx < 60) & (((s2_arm == "A0") & (s2_y == 0)) | (s2_cond == arm))
        y_u = (s2_cond[m] == arm).astype(int)
        tasks.append((arm, s2_net[m], s2_comb[m], s2_ulog[m], y_u, s2_b[m]))

    out_arms = {}
    with ProcessPoolExecutor(max_workers=4) as ex:
        for arm, ares in ex.map(_eval_arm, tasks):
            out_arms[arm] = ares
            print(f"Study II active [30,120)s {arm}: HGB T1={ares['HGB']['T1_net35']['cv_tpr']:.3f}@{ares['HGB']['T1_net35']['cv_far']*100:.1f}% "
                  f"T2={ares['HGB']['T2_pcap127']['cv_tpr']:.3f}@{ares['HGB']['T2_pcap127']['cv_far']*100:.1f}% "
                  f"(T2@5%={ares['HGB']['T2_pcap127']['tpr_at_5pct_far']:.3f})", flush=True)

    # Also compute frozen [30,130)s A11 paired_boot with proper 95% [q025, q975] for exact reference
    m130 = ((s2_arm == "A0") & (s2_widx >= 15) & (s2_widx < 65)) | (s2_cond == "A11")
    y130 = (s2_cond[m130] == "A11").astype(int)
    _, a11_130 = _eval_arm(("A11", s2_net[m130], s2_comb[m130], s2_ulog[m130], y130, s2_b[m130]))

    report = {
        "protocol": "STUDY2_PURE_ACTIVE_120S",
        "window_spec": "15 <= s2_widx < 60 ([30, 120) s active only; 900 A0 benign + 450 attack windows/arm)",
        "arms": out_arms,
        "a11_130s_reference_ci95": a11_130,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
