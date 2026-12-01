#!/usr/bin/env python3
"""Evaluate seven models on pooled Study IV windows in [30, 120) s (w_idx 15..59).
Models: LR, HGB, RF_d6, LightGBM, XGBoost (CUDA GPU), MLP, IsolationForest.
Inner calibration: 4 grouped inner folds (3, 3, 3, 2 batches) over the 11 training batches per outer LOBO fold.
Records: auc, tpr_at_5pct_far, oracle_tpr, cv_tpr, cv_far, in_tpr, in_far.
"""
from __future__ import annotations
import argparse
import json
import time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.05
LEVEL_IDX = list(range(28, 34))
MODELS = ("LR", "HGB", "RF_d6", "LightGBM", "XGBoost", "MLP", "IsolationForest")
ARMS = ("S1_BARO", "S2_ACC", "S3_GYRO", "C1_XY30", "C2_XY10", "C3_RAMP", "G1_GPS_OFF")


def make_model(name: str):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=0))
    if name == "HGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, random_state=0)
    if name == "RF_d6":
        return RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=0, n_jobs=-1)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, class_weight="balanced", random_state=0, verbose=-1, n_jobs=-1)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=0, eval_metric="logloss", tree_method="hist", device="cuda")
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=0))
    if name == "IsolationForest":
        return make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, random_state=0, n_jobs=-1))
    raise KeyError(name)


def fit_and_score(name: str, Xtr, ytr, Xte):
    m = make_model(name)
    if name == "IsolationForest":
        m.fit(Xtr[ytr == 0])
        return -m.score_samples(Xtr), -m.score_samples(Xte)
    if name == "XGBoost":
        pos = max(1, int((ytr == 1).sum()))
        neg = max(1, int((ytr == 0).sum()))
        m.set_params(scale_pos_weight=neg / pos)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xtr)[:, 1], m.predict_proba(Xte)[:, 1]


def center_levels(Xtr, ytr, Xte):
    Xtr = Xtr.copy()
    Xte = Xte.copy()
    ben = Xtr[ytr == 0][:, LEVEL_IDX]
    med = np.median(ben, axis=0) if len(ben) else np.zeros(len(LEVEL_IDX))
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr[:, LEVEL_IDX] -= med
    Xte[:, LEVEL_IDX] -= med
    return Xtr, Xte


def eval_lobo(X, y, batches, model_name: str, do_center: bool):
    uniq_b = sorted(np.unique(batches).tolist())
    n = len(y)
    oof = np.full(n, np.nan)
    pred_cv = np.zeros(n, dtype=bool)
    pred_in = np.zeros(n, dtype=bool)
    for b in uniq_b:
        te = batches == b
        tr = ~te
        Xtr, Xte = (center_levels(X[tr], y[tr], X[te]) if do_center else (X[tr], X[te]))
        s_tr, s_te = fit_and_score(model_name, Xtr, y[tr], Xte)
        oof[te] = s_te
        thr_in = float(np.quantile(s_tr[y[tr] == 0], 1.0 - ALPHA, method="higher"))
        pred_in[te] = s_te > thr_in

        rem = [ub for ub in uniq_b if ub != b]
        chunks = [rem[0:3], rem[3:6], rem[6:9], rem[9:11]]  # (3, 3, 3, 2) grouped batches
        b_tr, y_tr, X_tr_raw = batches[tr], y[tr], X[tr]
        inner_oof = np.full(tr.sum(), np.nan)
        for ch in chunks:
            ite = np.isin(b_tr, ch)
            itr = ~ite
            iXtr, iXte = (center_levels(X_tr_raw[itr], y_tr[itr], X_tr_raw[ite])
                          if do_center else (X_tr_raw[itr], X_tr_raw[ite]))
            _, is_te = fit_and_score(model_name, iXtr, y_tr[itr], iXte)
            inner_oof[ite] = is_te
        thr_cv = float(np.quantile(inner_oof[y_tr == 0], 1.0 - ALPHA, method="higher"))
        pred_cv[te] = s_te > thr_cv

    fpr, tpr, _ = roc_curve(y, oof)
    idx = np.where(fpr <= ALPHA)[0]
    return {
        "auc": float(roc_auc_score(y, oof)),
        "tpr_at_5pct_far": float(np.interp(ALPHA, fpr, tpr)),
        "oracle_tpr": float(tpr[idx[-1]]) if len(idx) else 0.0,
        "cv_tpr": float(pred_cv[y == 1].mean()),
        "cv_far": float(pred_cv[y == 0].mean()),
        "in_tpr": float(pred_in[y == 1].mean()),
        "in_far": float(pred_in[y == 0].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/study4_features.npz"), help="Study IV window arrays")
    parser.add_argument("--output", type=Path, default=Path("reproduced/colab_multimodel_s4_active120.json"), help="Output JSON")
    args = parser.parse_args()
    t0 = time.time()
    if not args.features.is_file():
        parser.error(f"feature archive does not exist: {args.features}")
    with np.load(args.features, allow_pickle=False) as d:
        X_net = d["X_net"].astype(np.float64)
        X_phys = d["X_phys"].astype(np.float64)
        X_ul_s1 = d["X_ul_s1"].astype(np.float64)
        X_ul_ext = d["X_ul_ext"].astype(np.float64)
        batch = d["batch"]
        arm_arr = d["arm"]
        widx = d["w_idx"]
        y = d["y"]

    tiers = [
        ("T1_net35", X_net, True),
        ("T2_pcap127", np.hstack([X_net, X_phys]), True),
        ("T3_s1_21", X_ul_s1, False),
        ("T3_full_48", np.hstack([X_ul_s1, X_ul_ext]), False),
    ]

    res = {"active120_pooled": {}, "window_spec": "15 <= w_idx < 60 ([30, 120) s)", "inner_cv_groups": "4 groups of (3,3,3,2) batches"}
    for arm in ARMS:
        tm = (widx >= 15) & (widx < 60) & ((arm_arr == "A0") | ((arm_arr == arm) & (y == 1)))
        yu, bu = y[tm], batch[tm]
        res["active120_pooled"][arm] = {}
        for tname, Xfull, dc in tiers:
            res["active120_pooled"][arm][tname] = {}
            Xu = Xfull[tm]
            for mn in MODELS:
                r = eval_lobo(Xu, yu, bu, mn, dc)
                res["active120_pooled"][arm][tname][mn] = r
                print(f"[{arm:10s} {tname:10s} {mn:15s}] cvTPR={r['cv_tpr']:.3f} cvFAR={r['cv_far']*100:.1f}% AUC={r['auc']:.3f}", flush=True)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output} ({time.time() - t0:.1f} s)", flush=True)


if __name__ == "__main__":
    main()
