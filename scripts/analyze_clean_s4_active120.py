#!/usr/bin/env python3
"""Evaluate Study IV detection and flight-level alarms in the [30, 120) s interval."""
from __future__ import annotations
import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import numpy as np
from scipy.stats import mannwhitneyu
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ALPHA = 0.05
N_BOOT = 5000
LEVEL_IDX = list(range(28, 34))
ARMS = ("S1_BARO", "S2_ACC", "S3_GYRO", "C1_XY30", "C2_XY10", "C3_RAMP", "G1_GPS_OFF")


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


def run_lobo_innercv(X: np.ndarray, y: np.ndarray, batches: np.ndarray, clf_name: str, do_center: bool = True):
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
    idx = np.where(fpr <= ALPHA)[0]
    oracle_tpr = float(tpr[idx[-1]]) if len(idx) else 0.0
    tpr_interp_05 = float(np.interp(ALPHA, fpr, tpr))
    return {
        "auc": float(roc_auc_score(y, oof)),
        "tpr_at_5pct_far": tpr_interp_05,
        "oracle_tpr": oracle_tpr,
        "in_tpr": float(pred_in[y == 1].mean()),
        "in_far": float(pred_in[y == 0].mean()),
        "cv_tpr": float(pred_cv[y == 1].mean()),
        "cv_far": float(pred_cv[y == 0].mean()),
        "pred_cv": pred_cv,
    }


def paired_batch_boot(pred_a: np.ndarray, pred_b: np.ndarray, y: np.ndarray, batches: np.ndarray, n_boot: int = N_BOOT, seed: int = 0):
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
    pt = float((pos_a.sum() - pos_b.sum()) / pos_n.sum())
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uniq_b), size=(n_boot, len(uniq_b)))
    deltas = (pos_a[idx].sum(axis=1) - pos_b[idx].sum(axis=1)) / np.maximum(pos_n[idx].sum(axis=1), 1.0)
    return {
        "point": pt,
        "q025": float(np.quantile(deltas, 0.025)),
        "q975": float(np.quantile(deltas, 0.975)),
        "q05": float(np.quantile(deltas, 0.05)),
        "q95": float(np.quantile(deltas, 0.95)),
    }


def flight_persistence_metrics(pred_cv: np.ndarray, y: np.ndarray, batches: np.ndarray, runidx: np.ndarray):
    fids = sorted({(int(b), int(r)) for b, r in zip(batches, runidx)})
    ben_cnts, atk_cnts = [], []
    for fb, fr in fids:
        fm = (batches == fb) & (runidx == fr)
        fy = int(y[fm][0])
        assert np.all(y[fm] == fy), "Mixed y within flight!"
        c = int(pred_cv[fm].sum())
        if fy == 0:
            ben_cnts.append(c)
        else:
            atk_cnts.append(c)
    ben_arr = np.asarray(ben_cnts, float)
    atk_arr = np.asarray(atk_cnts, float)
    out = {
        "n_ben_flights": len(ben_cnts),
        "n_atk_flights": len(atk_cnts),
        "ben_mean_alarms_per_90s_flight": float(ben_arr.mean()),
        "ben_mean_alarms_per_hour": float(ben_arr.mean() * 40.0),
        "atk_mean_alarms_per_90s_flight": float(atk_arr.mean()),
        "persistence": {},
    }
    for k in (1, 3, 5, 10):
        out["persistence"][f"k{k}"] = {
            "ben_flight_far": float((ben_arr >= k).mean()),
            "atk_flight_det": float((atk_arr >= k).mean()),
            "ben_alarms": int((ben_arr >= k).sum()),
            "atk_alarms": int((atk_arr >= k).sum()),
        }
    return out


def _eval_arm_worker(args):
    arm, t_sub, y, b, ridx, compute_ops = args
    arm_out = {}
    ops_out = {}
    for clf_name in ("LR", "HGB", "RF"):
        arm_out[clf_name] = {}
        preds = {}
        for tname, Xmat, dc in t_sub:
            res = run_lobo_innercv(Xmat, y, b, clf_name, do_center=dc)
            preds[tname] = res.pop("pred_cv")
            arm_out[clf_name][tname] = res
        for tname in ("T2_pcap127", "T3_s1_21", "T3_net_s1_56", "T3_full_48", "T3_net_full_83", "T3_all_175"):
            if tname in preds:
                arm_out[clf_name][f"delta_{tname}_minus_T1"] = paired_batch_boot(preds[tname], preds["T1_net35"], y, b)
        arm_out[clf_name]["delta_T1_minus_T0"] = paired_batch_boot(preds["T1_net35"], preds["T0_cnt5"], y, b)
        arm_out[clf_name]["delta_T3_full_48_minus_T2"] = paired_batch_boot(preds["T3_full_48"], preds["T2_pcap127"], y, b)
        if compute_ops and clf_name == "HGB":
            for tn in ("T1_net35", "T2_pcap127", "T3_full_48", "T3_all_175"):
                ops_out[tn] = flight_persistence_metrics(preds[tn], y, b, ridx)
    return arm, arm_out, ops_out


def eval_cross_wind_active120(y_arr, batch_arr, reg_arr, arm_arr, widx_arr, train_reg, test_reg, clf_name, tiers):
    out = {}
    for arm in ARMS:
        out[arm] = {}
        for tname, Xmat, dc in tiers:
            m_tr = (reg_arr == train_reg) & (widx_arr >= 15) & (widx_arr < 60) & ((arm_arr == "A0") | ((arm_arr == arm) & (y_arr == 1)))
            m_te = (reg_arr == test_reg) & (widx_arr >= 15) & (widx_arr < 60) & ((arm_arr == "A0") | ((arm_arr == arm) & (y_arr == 1)))
            Xtr_r, ytr, btr = Xmat[m_tr], y_arr[m_tr], batch_arr[m_tr]
            Xte_r, yte = Xmat[m_te], y_arr[m_te]
            uniq_b = sorted(np.unique(btr).tolist())
            inner_oof = np.full(len(ytr), np.nan)
            for ib in uniq_b:
                ite = btr == ib
                itr = ~ite
                iXtr, iXte = (center_levels(Xtr_r[itr], ytr[itr], Xtr_r[ite]) if dc else (Xtr_r[itr], Xtr_r[ite]))
                iclf = make_clf(clf_name).fit(iXtr, ytr[itr])
                inner_oof[ite] = iclf.predict_proba(iXte)[:, 1]
            thr = float(np.quantile(inner_oof[ytr == 0], 1.0 - ALPHA, method="higher"))
            Xtr_f, Xte_f = (center_levels(Xtr_r, ytr, Xte_r) if dc else (Xtr_r, Xte_r))
            clf = make_clf(clf_name).fit(Xtr_f, ytr)
            s_te = clf.predict_proba(Xte_f)[:, 1]
            pred = s_te > thr
            fpr, tpr, _ = roc_curve(yte, s_te)
            out[arm][tname] = {
                "auc": float(roc_auc_score(yte, s_te)),
                "transfer_tpr": float(pred[yte == 1].mean()),
                "transfer_far": float(pred[yte == 0].mean()),
                "tpr_at_5pct_far": float(np.interp(ALPHA, fpr, tpr)),
            }
    return out


def capture_footprint(summary: list[dict], raw_dir: Path | None) -> dict:
    """Measure capture sizes and rates only when every flight's files are available."""
    if raw_dir is None:
        return {"raw_sizes_available": False}
    pcap_kbs, ulog_kbs, pcap_mb, ulog_mb = [], [], [], []
    for r in summary:
        fd = raw_dir / f"batch{r['batch']}" / r["dir_name"]
        pb = (fd / "pcap/px4.pcap").stat().st_size
        logs = sorted(fd.glob("ulog/*/*.ulg"))
        if not logs:
            raise FileNotFoundError(f"Missing ULog under {fd / 'ulog'}")
        ub = logs[0].stat().st_size
        dur = float(r["dur_s"])
        pcap_kbs.append((pb / 1024.0) / dur)
        ulog_kbs.append((ub / 1024.0) / dur)
        pcap_mb.append(pb / (1024.0 * 1024.0))
        ulog_mb.append(ub / (1024.0 * 1024.0))
    return {
        "raw_sizes_available": True,
        "pcap_mean_mb": float(np.mean(pcap_mb)),
        "pcap_std_mb": float(np.std(pcap_mb)),
        "ulog_mean_mb": float(np.mean(ulog_mb)),
        "ulog_std_mb": float(np.std(ulog_mb)),
        "pcap_mean_kbs": float(np.mean(pcap_kbs)),
        "pcap_std_kbs": float(np.std(pcap_kbs)),
        "ulog_mean_kbs": float(np.mean(ulog_kbs)),
        "ulog_std_kbs": float(np.std(ulog_kbs)),
        "ulog_to_pcap_ratio": float(np.mean(ulog_kbs) / np.mean(pcap_kbs)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--features", type=Path, default=Path("data/study4_features.npz"), help="Study IV window arrays")
    parser.add_argument("--summary", type=Path, default=Path("data/confirm_run_summary.json"), help="Per-flight run summary")
    parser.add_argument("--frozen-results", type=Path, default=Path("results/clean_study4_results.json"), help="Reference for the [30, 130) s interval")
    parser.add_argument("--raw-dir", type=Path, help="Optional capture root containing batch*/flight directories")
    parser.add_argument("--output", type=Path, default=Path("reproduced/clean_study4_active120_results.json"), help="Output JSON")
    args = parser.parse_args()
    try:
        frozen_res = json.loads(args.frozen_results.read_text(encoding="utf-8"))
        crs = json.loads(args.summary.read_text(encoding="utf-8"))
        footprint = capture_footprint(crs, args.raw_dir)
        d = np.load(args.features, allow_pickle=False)
    except (OSError, ValueError) as exc:
        parser.exit(2, f"{parser.prog}: {exc}\n")
    X_net = d["X_net"]
    X_phys = d["X_phys"]
    X_ul_s1 = d["X_ul_s1"]
    X_ul_ext = d["X_ul_ext"]
    batch_arr = d["batch"]
    reg_arr = d["regime"]
    arm_arr = d["arm"]
    runidx_arr = d["run_index"]
    widx_arr = d["w_idx"]
    y_arr = d["y"]
    d.close()

    X_ul_full = np.hstack([X_ul_s1, X_ul_ext])
    tiers = [
        ("T0_cnt5", X_net[:, :5], False),
        ("T1_net35", X_net, True),
        ("T2_pcap127", np.hstack([X_net, X_phys]), True),
        ("T3_s1_21", X_ul_s1, False),
        ("T3_net_s1_56", np.hstack([X_net, X_ul_s1]), True),
        ("T3_full_48", X_ul_full, False),
        ("T3_net_full_83", np.hstack([X_net, X_ul_full]), True),
        ("T3_all_175", np.hstack([X_net, X_phys, X_ul_full]), True),
    ]

    # Detection and flight-level alarm persistence within the active interval.
    ladder_a120 = {}
    ops_pooled_hgb = {}
    for reg_name in ("W1_8_5", "W0_0_0", "POOLED"):
        m_reg = np.ones(len(y_arr), dtype=bool) if reg_name == "POOLED" else (reg_arr == reg_name)
        tasks = []
        for arm in ARMS:
            tm = m_reg & (widx_arr >= 15) & (widx_arr < 60) & ((arm_arr == "A0") | ((arm_arr == arm) & (y_arr == 1)))
            t_sub = [(tn, Xm[tm], dc) for tn, Xm, dc in tiers]
            tasks.append((arm, t_sub, y_arr[tm], batch_arr[tm], runidx_arr[tm], reg_name == "POOLED"))
        reg_res = {}
        with ProcessPoolExecutor(max_workers=4) as ex:
            for a_name, a_out, a_ops in ex.map(_eval_arm_worker, tasks):
                reg_res[a_name] = a_out
                if reg_name == "POOLED":
                    ops_pooled_hgb[a_name] = a_ops
        ladder_a120[reg_name] = reg_res
        print(f"Completed Pure Active [30, 120) s ladder for {reg_name}", flush=True)

    # 2. Cross-wind on [30, 120) s
    cw_tiers = [t for t in tiers if t[0] in ("T0_cnt5", "T1_net35", "T2_pcap127", "T3_s1_21", "T3_full_48", "T3_net_full_83")]
    cross_wind = {}
    for direction, tr_r, te_r in [("W1_to_W0", "W1_8_5", "W0_0_0"), ("W0_to_W1", "W0_0_0", "W1_8_5")]:
        cross_wind[direction] = {}
        for clf_name in ("LR", "HGB", "RF"):
            cross_wind[direction][clf_name] = eval_cross_wind_active120(
                y_arr, batch_arr, reg_arr, arm_arr, widx_arr, tr_r, te_r, clf_name, cw_tiers
            )
    print("Completed Cross-Wind [30, 120) s", flush=True)

    # 3. Frozen [30, 130) s vs Pure Active [30, 120) s sensitivity comparison
    f_pool = frozen_res["ladder_time_matched"]["POOLED"]
    sens_rows = []
    for arm in ARMS:
        for clf_name in ("LR", "HGB", "RF"):
            for tname in ("T1_net35", "T2_pcap127", "T3_s1_21", "T3_full_48"):
                old_tpr = f_pool[arm][clf_name][tname]["cv_tpr"]
                new_tpr = ladder_a120["POOLED"][arm][clf_name][tname]["cv_tpr"]
                old_far = f_pool[arm][clf_name][tname]["cv_far"]
                new_far = ladder_a120["POOLED"][arm][clf_name][tname]["cv_far"]
                sens_rows.append({
                    "arm": arm, "clf": clf_name, "tier": tname,
                    "tpr_130": old_tpr, "tpr_120": new_tpr, "diff_tpr": new_tpr - old_tpr,
                    "far_130": old_far, "far_120": new_far,
                })
    diffs = [abs(r["diff_tpr"]) for r in sens_rows]
    # Summarize FAR distribution in pure [30,120)s POOLED across all 168 (7 arms x 3 clfs x 8 tiers)
    all_fars = []
    for arm in ARMS:
        for clf_name in ("LR", "HGB", "RF"):
            for tn, _, _ in tiers:
                all_fars.append(ladder_a120["POOLED"][arm][clf_name][tn]["cv_far"])
    far_arr = np.asarray(all_fars, float)

    # 4. Per-arm G2 metadata audit + S3_GYRO gyro_bias[0] min/max proof + rc=0/3 breakdown
    fmeta = frozen_res["per_flight_meta"]
    g2_per_arm = {}
    for reg_name in ("POOLED", "W1_8_5", "W0_0_0"):
        sub_m = fmeta if reg_name == "POOLED" else [f for f in fmeta if f["regime"] == reg_name]
        ben = [f for f in sub_m if f["arm"] == "A0"]
        g2_per_arm[reg_name] = {}
        for arm in ARMS:
            aa = [f for f in sub_m if f["arm"] == arm]
            ya = [0] * len(ben) + [1] * len(aa)
            ri_b = [f["run_index"] for f in ben]
            ri_a = [f["run_index"] for f in aa]
            sl_b = [f["slot"] for f in ben]
            sl_a = [f["slot"] for f in aa]
            g2_per_arm[reg_name][arm] = {
                "run_index_auc": float(roc_auc_score(ya, ri_b + ri_a)),
                "run_index_p": float(mannwhitneyu(ri_a, ri_b, alternative="two-sided").pvalue),
                "slot_auc": float(roc_auc_score(ya, sl_b + sl_a)),
                "slot_p": float(mannwhitneyu(sl_a, sl_b, alternative="two-sided").pvalue),
            }

    # Physical non-overlap proof for S3_GYRO vs A0
    a0_gyr = [f["gyr0_bias_atk"] for f in fmeta if f["arm"] == "A0"]
    s3_gyr = [f["gyr0_bias_atk"] for f in fmeta if f["arm"] == "S3_GYRO"]
    a0_gyr_sep = {
        "a0_min": float(min(a0_gyr)), "a0_max": float(max(a0_gyr)),
        "s3_gyro_min": float(min(s3_gyr)), "s3_gyro_max": float(max(s3_gyr)),
        "zero_overlap": bool(max(s3_gyr) < min(a0_gyr)),
        "gap_rad_s": float(min(a0_gyr) - max(s3_gyr)),
    }

    # rc=0/3 breakdown & measured telemetry bandwidth
    rc_summary = {
        "n_total": len(crs),
        "n_rc0": sum(1 for r in crs if r["rc"] == 0),
        "n_rc3": sum(1 for r in crs if r["rc"] == 3),
        "n_a0": sum(1 for r in crs if r["arm"] == "A0"),
        "n_attack": sum(1 for r in crs if r["arm"] != "A0"),
        "a0_rc0": sum(1 for r in crs if r["arm"] == "A0" and r["rc"] == 0),
        "a0_rc3": sum(1 for r in crs if r["arm"] == "A0" and r["rc"] == 3),
        "w1_rc0": sum(1 for r in crs if r["regime"] == "W1_8_5" and r["rc"] == 0),
        "w1_rc3": sum(1 for r in crs if r["regime"] == "W1_8_5" and r["rc"] == 3),
        "w0_rc0": sum(1 for r in crs if r["regime"] == "W0_0_0" and r["rc"] == 0),
        "w0_rc3": sum(1 for r in crs if r["regime"] == "W0_0_0" and r["rc"] == 3),
    }

    # Measure HGB single-window inference latency (ms/window over 500 single-row predictions)
    lat_ms = {}
    tm_s3 = (widx_arr >= 15) & (widx_arr < 60) & ((arm_arr == "A0") | ((arm_arr == "S3_GYRO") & (y_arr == 1)))
    ys3 = (arm_arr[tm_s3] == "S3_GYRO").astype(int)
    for tname, Xfull, _ in tiers:
        if tname not in ("T1_net35", "T2_pcap127", "T3_full_48", "T3_all_175"):
            continue
        Xs = Xfull[tm_s3]
        clf = make_clf("HGB").fit(Xs, ys3)
        t0 = time.perf_counter()
        for i in range(500):
            clf.predict_proba(Xs[i : i + 1])
        dt_ms = (time.perf_counter() - t0) * 1000.0 / 500.0
        lat_ms[tname] = float(dt_ms)

    report = {
        "protocol": "CLEAN_STUDY4_ACTIVE_120S_DERIVED",
        "window_spec": "15 <= w_idx < 60 ([30, 120) s pure active injection, 45 windows/flight, 0 post-restore windows)",
        "counts": {"a0_windows": int(((widx_arr >= 15) & (widx_arr < 60) & (arm_arr == "A0")).sum()),
                   "arm_windows": int(((widx_arr >= 15) & (widx_arr < 60) & (arm_arr == "S3_GYRO")).sum())},
        "ladder_active120": ladder_a120,
        "pooled_far_summary": {
            "n_cells": int(len(far_arr)),
            "min_far": float(far_arr.min()),
            "max_far": float(far_arr.max()),
            "median_far": float(np.median(far_arr)),
            "n_gt_5pct": int((far_arr > 0.05).sum()),
            "n_outside_4_6pct": int(((far_arr < 0.04) | (far_arr > 0.06)).sum()),
        },
        "cross_wind_active120": cross_wind,
        "sensitivity_active120_vs_frozen130": {
            "mean_abs_diff_tpr": float(np.mean(diffs)),
            "max_abs_diff_tpr": float(np.max(diffs)),
            "rows": sens_rows,
        },
        "g2_per_arm": g2_per_arm,
        "s3_gyro_physical_nonoverlap": a0_gyr_sep,
        "flight_outcome_rc_breakdown": rc_summary,
        "operational_budget": {
            "pooled_hgb_persistence": ops_pooled_hgb,
            "telemetry_footprint": {**footprint, "hgb_single_window_ms": lat_ms},
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}", flush=True)


if __name__ == "__main__":
    main()
