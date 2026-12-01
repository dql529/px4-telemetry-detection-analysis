#!/usr/bin/env python3
"""Evaluate contiguous flight segments in the Hassler et al. hardware dataset."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, IsolationForest, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.05


def parse_blocks(csv_path: Path) -> list[tuple[str, str, pd.DataFrame]]:
    lines = csv_path.read_text(encoding="utf-8", errors="replace").splitlines()
    blocks = []
    cur_hdr = None
    cur_rows = []
    for ln in lines:
        if ln.startswith("timestamp_"):
            if cur_hdr is not None and cur_rows:
                blocks.append((cur_hdr, cur_rows))
            cur_hdr = [c.strip() for c in ln.split(",") if c.strip()]
            cur_rows = []
        else:
            if cur_hdr is not None:
                parts = ln.split(",")[:len(cur_hdr)]
                if len(parts) == len(cur_hdr):
                    cur_rows.append(parts)
    if cur_hdr is not None and cur_rows:
        blocks.append((cur_hdr, cur_rows))
    dfs = []
    for hdr, rows in blocks:
        df = pd.DataFrame(rows, columns=hdr)
        kind = "cyber" if hdr[0] == "timestamp_c" else "phys"
        for c in hdr[:-1]:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        lab = str(df["class"].iloc[0]).strip().lower()
        if "benign" in lab: norm = "benign"
        elif "dos" in lab: norm = "DoS"
        elif "replay" in lab: norm = "Replay"
        elif "evil" in lab: norm = "EvilTwin"
        elif "fdi" in lab: norm = "FDI"
        else: norm = lab
        df["class"] = norm
        dfs.append((kind, norm, df))
    return dfs


def make_model(name: str):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced", random_state=0))
    if name == "HGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, random_state=0)
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=0, n_jobs=1)
    if name == "RF_default":
        return RandomForestClassifier(n_estimators=200, max_depth=None, class_weight="balanced", random_state=0, n_jobs=1)
    if name == "LightGBM":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, class_weight="balanced", random_state=0, verbose=-1, n_jobs=1)
    if name == "XGBoost":
        from xgboost import XGBClassifier
        return XGBClassifier(n_estimators=150, max_depth=4, learning_rate=0.08, random_state=0, eval_metric="logloss", n_jobs=1)
    if name == "MLP":
        return make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=300, early_stopping=True, random_state=0))
    if name == "IsolationForest":
        return make_pipeline(StandardScaler(), IsolationForest(n_estimators=200, random_state=0, n_jobs=1))
    raise KeyError(name)


def fit_score(name: str, Xtr, ytr, Xte):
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


def eval_grouped_segments(X: np.ndarray, y: np.ndarray, seg_ids: np.ndarray, n_folds: int, clf_name: str):
    # Assign whole contiguous segments chronologically to n_folds per class (ZERO segment splitting)
    folds = np.zeros(len(y), int)
    for cls in (0, 1):
        cls_segs = sorted(np.unique(seg_ids[y == cls]).tolist())
        # Assign chronologically ordered segments into n_folds balanced buckets
        buckets = np.array_split(cls_segs, n_folds)
        for fk, bsegs in enumerate(buckets):
            for s in bsegs:
                folds[(y == cls) & (seg_ids == s)] = fk

    oof = np.full(len(y), np.nan)
    pred_in = np.zeros(len(y), dtype=bool)
    pred_cv = np.zeros(len(y), dtype=bool)
    for fk in range(n_folds):
        te = folds == fk
        tr = ~te
        assert len(set(seg_ids[te]) & set(seg_ids[tr])) == 0, "Segment leakage!"
        s_tr, s_te = fit_score(clf_name, X[tr], y[tr], X[te])
        oof[te] = s_te
        thr_in = float(np.quantile(s_tr[y[tr] == 0], 1.0 - ALPHA, method="higher"))
        pred_in[te] = s_te > thr_in

        f_tr, y_tr, X_tr = folds[tr], y[tr], X[tr]
        inner_oof = np.full(tr.sum(), np.nan)
        for ifk in [x for x in range(n_folds) if x != fk]:
            ite = f_tr == ifk
            itr = ~ite
            _, is_te = fit_score(clf_name, X_tr[itr], y_tr[itr], X_tr[ite])
            inner_oof[ite] = is_te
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
    }


def eval_forward_chronological(X: np.ndarray, y: np.ndarray, seg_ids: np.ndarray, clf_name: str):
    # Train & inner-CV calibrate strictly on earliest ~60% of segments per class; test strictly on final future ~40%
    tr_mask = np.zeros(len(y), dtype=bool)
    inner_folds = np.full(len(y), -1, int)
    for cls in (0, 1):
        cls_segs = sorted(np.unique(seg_ids[y == cls]).tolist())
        n_tr = max(3, int(round(0.6 * len(cls_segs))))
        tr_segs = cls_segs[:n_tr]
        for s in tr_segs:
            tr_mask[(y == cls) & (seg_ids == s)] = True
        for fk, bsegs in enumerate(np.array_split(tr_segs, 3)):
            for s in bsegs:
                inner_folds[(y == cls) & (seg_ids == s)] = fk
    te_mask = ~tr_mask
    assert len(set(seg_ids[tr_mask]) & set(seg_ids[te_mask])) == 0, "Forward holdout segment leakage!"

    s_tr, s_te = fit_score(clf_name, X[tr_mask], y[tr_mask], X[te_mask])
    thr_in = float(np.quantile(s_tr[y[tr_mask] == 0], 1.0 - ALPHA, method="higher"))
    pred_in = s_te > thr_in

    X_tr, y_tr, f_tr = X[tr_mask], y[tr_mask], inner_folds[tr_mask]
    inner_oof = np.full(tr_mask.sum(), np.nan)
    for fk in range(3):
        ite = f_tr == fk
        itr = ~ite
        _, is_te = fit_score(clf_name, X_tr[itr], y_tr[itr], X_tr[ite])
        inner_oof[ite] = is_te
    thr_cv = float(np.quantile(inner_oof[y_tr == 0], 1.0 - ALPHA, method="higher"))
    pred_cv = s_te > thr_cv

    fpr, tpr, _ = roc_curve(y[te_mask], s_te)
    return {
        "n_tr": int(tr_mask.sum()),
        "n_te": int(te_mask.sum()),
        "auc": float(roc_auc_score(y[te_mask], s_te)),
        "tpr_at_5pct_far": float(np.interp(ALPHA, fpr, tpr)),
        "in_tpr": float(pred_in[y[te_mask] == 1].mean()),
        "in_far": float(pred_in[y[te_mask] == 0].mean()),
        "cv_tpr": float(pred_cv[y[te_mask] == 1].mean()),
        "cv_far": float(pred_cv[y[te_mask] == 0].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--hassler-dir", type=Path, required=True, help="Directory containing Dataset_T-ITS.csv")
    parser.add_argument("--output", type=Path, default=Path("reproduced/external_hassler_seggroup_audit.json"), help="Output JSON")
    args = parser.parse_args()
    csv_path = args.hassler_dir / "Dataset_T-ITS.csv"
    if not csv_path.is_file():
        parser.error(f"dataset does not exist: {csv_path}")
    dfs = parse_blocks(csv_path)
    by_key = {(k, n): df for k, n, df in dfs}
    c_cols = [c for c in by_key[("cyber", "benign")].columns if c not in ("timestamp_c", "class", "frame.number")]
    p_cols = [c for c in by_key[("phys", "benign")].columns if c not in ("timestamp_p", "class")]

    rows = []
    seg_counter = 0
    seg_counts_by_class = {}
    for norm in ("benign", "DoS", "Replay"):
        gc = by_key[("cyber", norm)].sort_values("timestamp_c")
        gp = by_key[("phys", norm)].sort_values("timestamp_p")
        pts = gp["timestamp_p"].values
        segs = np.split(gp, np.where(np.diff(pts) > 30.0)[0] + 1)
        n_cls_segs = 0
        # Sort segments strictly chronologically by start timestamp
        segs_ordered = sorted(segs, key=lambda df: float(df["timestamp_p"].min()))
        for g_ps in segs_ordered:
            t0, t1 = float(g_ps["timestamp_p"].min()), float(g_ps["timestamp_p"].max())
            g_cs = gc[(gc["timestamp_c"] >= t0) & (gc["timestamp_c"] <= t1)]
            if len(g_cs) == 0:
                continue
            seg_rows = 0
            t = t0
            while t + 2.0 <= t1:
                wp = g_ps[(g_ps["timestamp_p"] >= t) & (g_ps["timestamp_p"] < t + 2.0)]
                wc = g_cs[(g_cs["timestamp_c"] >= t) & (g_cs["timestamp_c"] < t + 2.0)]
                if len(wp) >= 1 and len(wc) >= 1:
                    ts_c = wc["timestamp_c"].values
                    iat = np.diff(ts_c) if len(ts_c) > 1 else np.array([2.0])
                    c_ab = [
                        float(len(wc)), float(wc["frame.len"].sum()), float(wc["frame.len"].mean()),
                        float(np.log1p(max(float(iat.mean()), 0.0) * 1e3)),
                        float(np.log1p(max(float(iat.std()), 0.0) * 1e3)),
                    ]
                    c_full = np.nan_to_num(wc[c_cols].mean().values, nan=0.0).tolist() + c_ab
                    p_vec = np.nan_to_num(wp[p_cols].mean().values, nan=0.0).tolist()
                    rows.append({"label": norm, "seg_id": seg_counter, "t": t, "c_ab": c_ab, "c_full": c_full, "phys": p_vec})
                    seg_rows += 1
                t += 2.0
            if seg_rows > 0:
                seg_counter += 1
                n_cls_segs += 1
        seg_counts_by_class[norm] = n_cls_segs

    labs = np.array([r["label"] for r in rows])
    seg_ids = np.array([r["seg_id"] for r in rows], int)
    X_cab = np.array([r["c_ab"] for r in rows], float)
    X_cfull = np.array([r["c_full"] for r in rows], float)
    X_phys = np.array([r["phys"] for r in rows], float)

    no_baro_idx = [p_cols.index(c) for c in ("height", "x_speed", "y_speed", "z_speed", "pitch", "roll", "yaw")]
    with_baro_idx = no_baro_idx + [p_cols.index("barometer")]
    X_pnb = X_phys[:, no_baro_idx]
    X_pwb = X_phys[:, with_baro_idx]
    X_fused_nb = np.hstack([X_cfull, X_pnb])

    out = {
        "segment_counts": seg_counts_by_class,
        "window_counts": {k: int((labs == k).sum()) for k in ("benign", "DoS", "Replay")},
        "seggroup_cv": {},
        "forward_holdout": {},
        "seggroup_7model_dos": {},
    }

    mods = [
        ("C_cnt_tm", X_cab),
        ("C_full", X_cfull),
        ("Phys_noBaro", X_pnb),
        ("Phys_withBaro", X_pwb),
        ("Fused_noBaro", X_fused_nb),
    ]
    for atk in ("DoS", "Replay"):
        m = (labs == "benign") | (labs == atk)
        ym = (labs[m] == atk).astype(int)
        sm = seg_ids[m]
        out["seggroup_cv"][atk] = {}
        out["forward_holdout"][atk] = {}
        for mname, Xm in mods:
            out["seggroup_cv"][atk][mname] = {}
            out["forward_holdout"][atk][mname] = {}
            for clfn in ("LR", "HGB", "RF", "RF_default"):
                r5 = eval_grouped_segments(Xm[m], ym, sm, 5, clfn)
                rfwd = eval_forward_chronological(Xm[m], ym, sm, clfn)
                out["seggroup_cv"][atk][mname][clfn] = r5
                out["forward_holdout"][atk][mname][clfn] = rfwd
                print(f"[{atk:6s} {mname:13s} {clfn:10s}] 5segCV AUC={r5['auc']:.3f} cv={r5['cv_tpr']:.3f}@{r5['cv_far']*100:.1f}% inFAR={r5['in_far']*100:.1f}% | fwd AUC={rfwd['auc']:.3f} cv={rfwd['cv_tpr']:.3f}@{rfwd['cv_far']*100:.1f}%", flush=True)

    # Seven-model comparison on the DoS segments.
    m_dos = (labs == "benign") | (labs == "DoS")
    y_dos = (labs[m_dos] == "DoS").astype(int)
    s_dos = seg_ids[m_dos]
    for mname, Xm in [("C_full", X_cfull[m_dos]), ("Fused_noBaro", X_fused_nb[m_dos])]:
        out["seggroup_7model_dos"][mname] = {}
        for mn in ("LR", "HGB", "RF", "LightGBM", "XGBoost", "MLP", "IsolationForest"):
            out["seggroup_7model_dos"][mname][mn] = eval_grouped_segments(Xm, y_dos, s_dos, 5, mn)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
