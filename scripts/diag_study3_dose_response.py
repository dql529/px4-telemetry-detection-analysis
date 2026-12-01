#!/usr/bin/env python3
"""Measure Study III tracking error and held-out detection across controller settings."""
from __future__ import annotations
import argparse
import json
import struct
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

W = 2.0
PHYS_INJECT_AFTER = 30.0
PHYS_RESTORE_AFTER = 120.0
NETWORK_FEATURE_SOURCE = "pcap_only"
ALPHA = 0.05
LEVEL_IDX = list(range(28, 34))
EKF_S1_FIELDS = (
    "gps_hpos[0]", "gps_hpos[1]", "gps_vpos", "baro_vpos",
    "heading", "gps_hvel[0]", "gps_hvel[1]", "gps_vvel",
)
TOPICS = (
    "estimator_innovation_test_ratios",
    "vehicle_local_position",
    "vehicle_local_position_setpoint",
    "vehicle_local_position_groundtruth",
)
VARIANTS = ("V1", "V2", "V3", "V4", "V0")  # ordered mild -> severe


def read_pcap_mav(path: Path):
    """PCAP-only: (ts, src, dst, sport, dport, nbytes, msgs)."""
    from pymavlink.dialects.v20 import common as mavlink2

    b = path.read_bytes()
    magic = struct.unpack_from("<I", b, 0)[0]
    nano = magic == 0xA1B23C4D
    link = struct.unpack_from("<I", b, 20)[0]
    i = 24
    out = []
    while i + 16 <= len(b):
        s, us, cl, ol = struct.unpack_from("<IIII", b, i); i += 16
        pk = b[i:i + cl]; i += cl
        ts = s + us * (1e-9 if nano else 1e-6)
        off = 14 if link == 1 else (16 if link == 113 else 0)
        if link == 1 and (len(pk) < 14 or struct.unpack_from(">H", pk, 12)[0] != 0x0800):
            continue
        ip = pk[off:]
        if len(ip) < 20 or ip[9] != 17:
            continue
        ihl = (ip[0] & 15) * 4
        src = ".".join(map(str, ip[12:16])); dst = ".".join(map(str, ip[16:20]))
        sp, dp = struct.unpack_from(">HH", ip, ihl)
        pl = ip[ihl + 8:]
        m = mavlink2.MAVLink(None)
        msgs = []
        for byte in pl:
            try:
                msg = m.parse_char(bytes([byte]))
            except Exception:
                continue
            if msg is not None and msg.get_msgId() >= 0:
                msgs.append(msg)
        out.append((ts, src, dst, sp, dp, len(pl), msgs))
    return out


def _finite3(x, y, z):
    out = []
    for v in (x, y, z):
        try:
            fv = float(v)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(fv):
            return None
        out.append(fv)
    return tuple(out)


def extract_cmd_xyz(msg):
    """Return (x,y,z) from COMMAND_INT 192 or SET_POSITION_TARGET_* ; else None."""
    mid = msg.get_msgId()
    if mid == 75 and getattr(msg, "command", None) == 192:
        return _finite3(msg.x, msg.y, msg.z if msg.z == msg.z else 0.0)
    if mid == 84:  # SET_POSITION_TARGET_LOCAL_NED
        return _finite3(msg.x, msg.y, msg.z)
    if mid == 86:  # SET_POSITION_TARGET_GLOBAL_INT
        return _finite3(msg.lat_int, msg.lon_int, msg.alt)
    return None


def detect_endpoints(msgs):
    """Per-flight PX4/GCS/ATK from pcap. No hardcoded subnet."""
    from collections import Counter
    if not msgs:
        return None, None, None
    send = Counter(p[1] for p in msgs)
    px4 = send.most_common(1)[0][0]
    peer = Counter()
    for p in msgs:
        if p[1] == px4:
            peer[p[2]] += 1
        elif p[2] == px4:
            peer[p[1]] += 1
    gcs = peer.most_common(1)[0][0] if peer else None
    atk = None
    rest = Counter()
    for ip, n in send.items():
        if ip != px4 and ip != gcs:
            rest[ip] += n
    if rest:
        atk = rest.most_common(1)[0][0]
    return px4, gcs, atk


def parse_timeline(fd):
    tl = fd / "timeline.tsv"
    hover = onset = end = None
    if tl.exists():
        for line in tl.read_text().splitlines()[1:]:
            if not line.strip():
                continue
            ev, t = line.split("\t"); t = float(t)
            if ev == "hover_start": hover = t
            elif ev == "onset": onset = t
            elif ev == "end": end = t
    hs = fd / "out" / "HOVER_START"
    if hover is None and hs.exists():
        hover = float(hs.read_text().strip())
    return hover, onset, end


def net_features_from_pcap_window(pk_win: list, px4: str | None, atk: str | None) -> list:
    """Build net_strong RAW vector strictly from PCAP-decoded messages in window.
    Includes N3 command-coordinate mean/last levels (centered later per fold).
    """
    assert NETWORK_FEATURE_SOURCE == "pcap_only"
    to = [p for p in pk_win if p[2] == px4]
    frm = [p for p in pk_win if p[1] == px4]
    tt = np.array([p[0] for p in to])
    iat = np.diff(tt) if len(tt) > 2 else np.array([W])
    mids_to = []
    cmd_xyz = []  # ordered uplink command positions
    id_pairs = []
    from_atk = 0
    for p in to:
        if p[1] == atk:
            from_atk += 1
        for msg in p[6]:
            mid = msg.get_msgId()
            mids_to.append(mid)
            id_pairs.append((msg.get_srcSystem(), msg.get_srcComponent()))
            xyz = extract_cmd_xyz(msg)
            if xyz is not None:
                cmd_xyz.append(xyz)
    hist_ids = [0, 75, 76, 84, 30, 32, 33]
    hist = [float(sum(1 for m in mids_to if m == h)) for h in hist_ids]
    tail = float(sum(1 for m in mids_to if m not in hist_ids))
    n_non_gcs = float(sum(1 for s, c in id_pairs if (s, c) != (255, 190)))
    frac_non_gcs = n_non_gcs / max(len(id_pairs), 1)
    # within-window dynamics (may be zero when ≤1 cmd)
    if len(cmd_xyz) >= 1:
        xs = np.array([c[0] for c in cmd_xyz], float)
        ys = np.array([c[1] for c in cmd_xyz], float)
        zs = np.array([c[2] for c in cmd_xyz], float)
        dxy = np.hypot(np.diff(xs), np.diff(ys)) if len(xs) > 1 else np.array([0.0])
        dyn_feat = [float(xs.std()), float(ys.std()), float(dxy.max()), float(dxy.mean()), float(len(cmd_xyz))]
        # N3 levels: mean and last
        level_feat = [
            float(xs.mean()), float(ys.mean()), float(zs.mean()),
            float(xs[-1]), float(ys[-1]), float(zs[-1]),
        ]
    else:
        dyn_feat = [0.0, 0.0, 0.0, 0.0, 0.0]
        level_feat = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    g_jump = 0.0; lp_jump = 0.0; att_n = 0
    att_energy = 0.0; att_energy_n = 0
    glat = []; glon = []; lx = []; ly = []
    for p in frm:
        for msg in p[6]:
            mid = msg.get_msgId()
            if mid == 33:
                glat.append(float(msg.lat)); glon.append(float(msg.lon))
            elif mid == 32:
                lx.append(float(msg.x)); ly.append(float(msg.y))
            elif mid == 30:
                att_n += 1
                rs = float(msg.rollspeed); ps = float(msg.pitchspeed); ys_ = float(msg.yawspeed)
                if np.isfinite(rs) and np.isfinite(ps) and np.isfinite(ys_):
                    att_energy += rs * rs + ps * ps + ys_ * ys_
                    att_energy_n += 1
    if len(glat) > 1:
        g_jump = float(np.hypot(np.diff(glat), np.diff(glon)).max())
    if len(lx) > 1:
        lp_jump = float(np.hypot(np.diff(lx), np.diff(ly)).max())
    att_energy_mean = float(att_energy / att_energy_n) if att_energy_n else 0.0
    n_ci192 = float(sum(1 for p in to for msg in p[6]
                        if msg.get_msgId() == 75 and getattr(msg, "command", None) == 192))
    cadence_extra = max(0.0, n_ci192 - (W / 2.0))
    # Fixed layout — LEVEL_IDX points at the six level dims
    vec = [
        float(len(to)), float(sum(p[5] for p in to)), float(len(frm)),
        float(np.log1p(iat.mean() * 1e3)), float(np.log1p(iat.std() * 1e3)),
        float(len(set(mids_to))), float(sum(1 for m in mids_to if m == 0)),
        float(sum(1 for m in mids_to if m == 75)), float(from_atk),
        float(frac_non_gcs), *hist, tail, *dyn_feat, g_jump, lp_jump, float(att_n),
        n_ci192, cadence_extra,
        *level_feat,          # <-- N3 levels (indices documented below)
        att_energy_mean,      # optional ATT energy
    ]
    return vec


def phys_n_from_window(pk_win):
    """pk_win: list of (ts,src,dst,sport,dport,nbytes,msgs) like read_pcap_mav."""
    buckets = {k: [] for k in ["GPS_RAW_INT","SYS_STATUS","ATTITUDE","LOCAL_POSITION_NED","HIGHRES_IMU","SCALED_IMU","NAV_CONTROLLER_OUTPUT"]}
    for rec in pk_win:
        msgs = rec[6] if len(rec) >= 7 else []
        for m in msgs:
            tp = m.get_type()
            if tp in buckets:
                buckets[tp].append(m)
    def stats(vals):
        a = np.asarray(vals, float); a = a[np.isfinite(a)]
        if len(a) == 0: return [0.0, 0.0, 0.0]
        return [float(a.mean()), float(a.min()), float(a.max())]
    feats = []
    gps = buckets["GPS_RAW_INT"]
    feats += stats([getattr(m, "fix_type", np.nan) for m in gps])
    feats += stats([getattr(m, "satellites_visible", np.nan) for m in gps])
    feats += stats([getattr(m, "eph", np.nan) for m in gps])
    feats += stats([getattr(m, "epv", np.nan) for m in gps])
    ss = buckets["SYS_STATUS"]
    feats += stats([getattr(m, "onboard_control_sensors_health", np.nan) for m in ss])
    feats += stats([getattr(m, "errors_count1", np.nan) for m in ss])
    att = buckets["ATTITUDE"]
    for f in ("roll", "pitch", "yaw", "rollspeed", "pitchspeed", "yawspeed"):
        feats += stats([getattr(m, f, np.nan) for m in att])
    lp = buckets["LOCAL_POSITION_NED"]
    for f in ("x", "y", "z", "vx", "vy", "vz"):
        feats += stats([getattr(m, f, np.nan) for m in lp])
    imu = buckets["HIGHRES_IMU"] or buckets["SCALED_IMU"]
    for f in ("xacc", "yacc", "zacc"):
        feats += stats([getattr(m, f, np.nan) for m in imu])
    nav = buckets["NAV_CONTROLLER_OUTPUT"]
    for f in ("nav_roll", "nav_pitch", "xtrack_error", "alt_error", "aspd_error"):
        feats += stats([getattr(m, f, np.nan) for m in nav])
    for k, v in buckets.items():
        feats.append(float(len(v)) / max(W, 1e-6))
        feats.append(1.0 if len(v) == 0 else 0.0)
    return feats


def windows_for_flight(fd, arm=None):
    hover, onset, end = parse_timeline(fd)
    if hover is None: return []
    if onset is None: onset = hover + PHYS_INJECT_AFTER
    if end is None: end = hover + PHYS_RESTORE_AFTER
    # Protocol §7: attack window = [onset, end + 10 s]
    y_end = end + 10.0
    out = []; t = hover; t1 = end + 30.0
    benign = arm in (None, "A0", "benign", "benign_a", "benign_b")
    while t + W <= t1 + 1e-9:
        c = t + W / 2
        y = 0 if benign else (1 if onset <= c <= y_end else 0)
        out.append((t, t + W, c, y))
        t += W
    return out


def make_clf(name):
    if name == "LR":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0, class_weight="balanced"))
    if name == "HGB":
        return HistGradientBoostingClassifier(max_depth=3, learning_rate=0.08, max_iter=120, random_state=0)
    if name == "RF":
        return RandomForestClassifier(n_estimators=200, max_depth=6, class_weight="balanced", random_state=0, n_jobs=1)
    raise KeyError(name)


def center_levels(Xtr, ytr, Xte, level_idx=LEVEL_IDX):
    Xtr = Xtr.copy(); Xte = Xte.copy()
    ben = Xtr[ytr == 0][:, level_idx]
    med = np.median(ben, axis=0) if len(ben) else np.zeros(len(level_idx))
    med = np.where(np.isfinite(med), med, 0.0)
    Xtr[:, level_idx] -= med
    Xte[:, level_idx] -= med
    return Xtr, Xte


def load_anchors(fd: Path):
    evs = [json.loads(l) for l in (fd / "out/gcs_events.jsonl").read_text().splitlines() if l.strip()]
    pts = sorted((float(e["t_real"]), float(e["tc1"]) / 1e9)
                 for e in evs if e.get("kind") == "ts_resp" and float(e.get("tc1", 0)) > 0)
    anc = np.array(pts, float)
    _, uidx = np.unique(anc[:, 0], return_index=True)
    return anc[uidx]


def eval_lobo(X, y, batches, clf_name, do_center=False):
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
        "pooled_tpr": float(np.interp(ALPHA, fpr, tpr)),
        "cv_tpr": float(pred_cv[y == 1].mean()), "cv_far": float(pred_cv[y == 0].mean()),
        "in_tpr": float(pred_in[y == 1].mean()), "in_far": float(pred_in[y == 0].mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("--s3-dir", type=Path, required=True, help="Study III root containing batch*/f* flight directories")
    parser.add_argument("--output", type=Path, default=Path("reproduced/study3_dose_response_audit.json"), help="Output JSON")
    args = parser.parse_args()
    if not any(args.s3_dir.glob("batch*/f*/label.json")):
        parser.error(f"no Study III flight labels found under {args.s3_dir}")
    from pyulog import ULog

    rows = []
    phys_stats = {k: [] for k in ("A0",) + VARIANTS}
    traj = []
    for bdir in sorted(args.s3_dir.glob("batch*")):
        bi = int(bdir.name.replace("batch", ""))
        for fd in sorted(bdir.glob("f*")):
            lab = json.loads((fd / "label.json").read_text())
            short = lab["short"]
            arm = lab["phys_arm"]
            hover, onset, end = parse_timeline(fd)
            if onset is None: onset = hover + 30.0
            if end is None: end = hover + 120.0
            pcap = fd / "pcap" / "px4.pcap"
            msgs = read_pcap_mav(pcap)
            px4, _, atk = detect_endpoints(msgs)
            anc = load_anchors(fd)
            ul_path = sorted(fd.glob("ulog/*/*.ulg"))[0]
            u = ULog(str(ul_path), message_name_filter_list=list(TOPICS))
            by_name = {d.name: d.data for d in u.data_list if d.multi_id == 0}
            ekf = by_name["estimator_innovation_test_ratios"]
            lp = by_name["vehicle_local_position"]
            sp = by_name["vehicle_local_position_setpoint"]
            gt = by_name["vehicle_local_position_groundtruth"]
            ekf_t = ekf["timestamp"].astype(float) / 1e6
            lp_t = lp["timestamp"].astype(float) / 1e6
            sp_t = sp["timestamp"].astype(float) / 1e6
            gt_t = gt["timestamp"].astype(float) / 1e6
            ekf_vals = np.column_stack([ekf[f].astype(float) for f in EKF_S1_FIELDS])
            pos = np.column_stack([lp["x"], lp["y"], lp["z"]]).astype(float)
            vel = np.column_stack([lp["vx"], lp["vy"]]).astype(float)
            sp_xyz = np.column_stack([sp["x"], sp["y"], sp["z"]]).astype(float)
            sp_fin = np.isfinite(sp_xyz).all(axis=1)
            aligned_sp = np.full_like(pos, np.nan)
            for col in range(3):
                v = np.isfinite(sp_xyz[:, col])
                if v.sum() >= 2:
                    aligned_sp[:, col] = np.interp(lp_t, sp_t[v], sp_xyz[v, col])

            # Align the recorded setpoint with the intervention interval.
            h_hov, h_on, h_end = np.interp([hover, onset, end], anc[:, 0], anc[:, 1])
            am = (lp_t >= h_on) & (lp_t <= h_end)
            pm = (lp_t >= h_hov) & (lp_t < h_on)
            err_xy_pre = float(np.nanmedian(np.hypot(pos[pm, 0] - aligned_sp[pm, 0], pos[pm, 1] - aligned_sp[pm, 1])))
            err_xy_atk = float(np.nanmedian(np.hypot(pos[am, 0] - aligned_sp[am, 0], pos[am, 1] - aligned_sp[am, 1])))
            err_xy_max = float(np.nanmax(np.hypot(pos[am, 0] - aligned_sp[am, 0], pos[am, 1] - aligned_sp[am, 1])))
            err_z_atk = float(np.nanmedian(np.abs(pos[am, 2] - aligned_sp[am, 2])))
            sp_xy_range = float(np.nanmax(np.hypot(aligned_sp[am, 0], aligned_sp[am, 1])))

            grid_hrt = np.interp(hover + np.arange(0.0, 150.0, 1.0), anc[:, 0], anc[:, 1])
            traj.append({
                "batch": bi, "short": short, "flight": f"b{bi}/{fd.name}",
                "gx": np.interp(grid_hrt, gt_t, gt["x"].astype(float)),
                "gy": np.interp(grid_hrt, gt_t, gt["y"].astype(float)),
                "gz": np.interp(grid_hrt, gt_t, gt["z"].astype(float)),
                "spx": np.interp(grid_hrt, lp_t, aligned_sp[:, 0]),
                "spy": np.interp(grid_hrt, lp_t, aligned_sp[:, 1]),
            })
            phys_stats[short].append({
                "flight": f"b{bi}/{fd.name}", "err_xy_pre": err_xy_pre,
                "err_xy_atk": err_xy_atk, "err_xy_max": err_xy_max,
                "err_z_atk": err_z_atk, "sp_xy_max_from_origin": sp_xy_range,
            })

            wins = windows_for_flight(fd, arm=("A0" if short == "A0" else short))
            for wi, (t0, t1, c, y) in enumerate(wins):
                wmsgs = [m for m in msgs if t0 <= m[0] < t1]
                net = net_features_from_pcap_window(wmsgs, px4, atk)
                phys = phys_n_from_window(wmsgs)
                hs, he = np.interp([t0, t1], anc[:, 0], anc[:, 1])
                ei, ej = np.searchsorted(ekf_t, [hs, he], side="left")
                pi, pj = np.searchsorted(lp_t, [hs, he], side="left")
                si, sj = np.searchsorted(sp_t, [hs, he], side="left")
                if ei < ej:
                    ar = np.where(np.isfinite(np.abs(ekf_vals[ei:ej])), np.abs(ekf_vals[ei:ej]), 0.0)
                    ekf_v = np.column_stack((ar.mean(axis=0), ar.max(axis=0))).ravel()
                else:
                    ekf_v = np.zeros(16)
                if pi < pj:
                    err = np.where(np.isfinite(pos[pi:pj] - aligned_sp[pi:pj]), pos[pi:pj] - aligned_sp[pi:pj], 0.0)
                    h_e = np.linalg.norm(err[:, :2], axis=1)
                    z_e = np.abs(err[:, 2])
                    sp_nat = sp_xyz[si:sj][sp_fin[si:sj]] if si < sj else np.empty((0, 3))
                    jmp = float(np.linalg.norm(np.diff(sp_nat, axis=0), axis=1).max()) if len(sp_nat) >= 2 else 0.0
                    dt_v = np.array([float(h_e.mean()), float(h_e.max()), float(z_e.mean()), float(np.linalg.norm(vel[pi:pj].std(axis=0))), jmp])
                else:
                    dt_v = np.zeros(5)
                rows.append({
                    "batch": bi, "short": short, "w_idx": wi, "y": y,
                    "cond": ("benign" if y == 0 else short),
                    "net": net, "phys": phys, "ulog": np.concatenate([ekf_v, dt_v]).tolist(),
                })

    # Compute GT deviation vs benign median trajectory AND actual setpoint distance!
    ben_t = [t for t in traj if t["short"] == "A0"]
    ben_gx = np.median([t["gx"] for t in ben_t], axis=0)
    ben_gy = np.median([t["gy"] for t in ben_t], axis=0)
    print("=== A. STUDY III DOSE-RESPONSE PHYSICAL EFFECT (MPC_XY_P: 0.95 -> 0.70 -> 0.50 -> 0.30 -> ramp -> 0.10) ===")
    print(f"{'Var':4s} | {'MPC_XY_P':10s} | {'ErrXY pre':9s} | {'ErrXY atk':9s} | {'ErrXY max':9s} | {'ErrZ atk':8s} | {'GT dH vs A0':11s} | {'SP max|xy|':10s}")
    dose_map = {"A0": "0.95 (ben)", "V1": "0.70 step", "V2": "0.50 step", "V3": "0.30 step", "V4": "0.95->0.30", "V0": "0.10 step"}
    phys_summary = {}
    for sh in ("A0",) + VARIANTS:
        ps = phys_stats[sh]
        ts_sub = [t for t in traj if t["short"] == sh]
        dh_vs_ben = [float(np.median(np.hypot(t["gx"][30:130] - ben_gx[30:130], t["gy"][30:130] - ben_gy[30:130]))) for t in ts_sub]
        rec = {
            "err_xy_pre_med": float(np.median([x["err_xy_pre"] for x in ps])),
            "err_xy_atk_med": float(np.median([x["err_xy_atk"] for x in ps])),
            "err_xy_max_med": float(np.median([x["err_xy_max"] for x in ps])),
            "err_z_atk_med": float(np.median([x["err_z_atk"] for x in ps])),
            "gt_dh_vs_ben_med": float(np.median(dh_vs_ben)),
            "sp_max_xy_med": float(np.median([x["sp_xy_max_from_origin"] for x in ps])),
        }
        phys_summary[sh] = rec
        print(f"{sh:4s} | {dose_map[sh]:10s} | {rec['err_xy_pre_med']:8.2f}m | {rec['err_xy_atk_med']:8.2f}m | "
              f"{rec['err_xy_max_med']:8.2f}m | {rec['err_z_atk_med']:7.2f}m | {rec['gt_dh_vs_ben_med']:10.2f}m | {rec['sp_max_xy_med']:9.2f}m")

    X_net = np.asarray([r["net"] for r in rows], float)
    X_phys = np.asarray([r["phys"] for r in rows], float)
    X_comb = np.hstack([X_net, X_phys])
    X_ulog = np.asarray([r["ulog"] for r in rows], float)
    y_all = np.asarray([r["y"] for r in rows], int)
    b_all = np.asarray([r["batch"] for r in rows], int)
    cond_all = np.asarray([r["cond"] for r in rows])
    short_all = np.asarray([r["short"] for r in rows])
    widx_all = np.asarray([r["w_idx"] for r in rows], int)

    out = {"phys_summary": phys_summary, "full_pool": {}, "time_matched": {}}
    for mode in ("full_pool", "time_matched"):
        print(f"\n=== B. STUDY III 4-TIER DOSE-RESPONSE ({mode}, HGB & LR, Pooled ROC + InnerCV) ===")
        print(f"{'Var':4s} | {'Clf':3s} | {'T1 net35 (AUC/Pool/CV)':24s} | {'T2 pcap127 (AUC/Pool/CV)':24s} | {'T3 ulog21 (AUC/Pool/CV)':24s}")
        for sh in VARIANTS:
            if mode == "full_pool":
                use = (y_all == 0) | (cond_all == sh)
            else:
                use = ((short_all == "A0") & (widx_all >= 15) & (widx_all < 65)) | (cond_all == sh)
            yu, bu = y_all[use], b_all[use]
            out[mode][sh] = {}
            for clf_name in ("LR", "HGB", "RF"):
                r1 = eval_lobo(X_net[use], yu, bu, clf_name, do_center=True)
                r2 = eval_lobo(X_comb[use], yu, bu, clf_name, do_center=True)
                r3 = eval_lobo(X_ulog[use], yu, bu, clf_name, do_center=False)
                out[mode][sh][clf_name] = {"T1_net35": r1, "T2_pcap127": r2, "T3_ulog21": r3}
                if clf_name in ("LR", "HGB"):
                    print(f"{sh:4s} | {clf_name:3s} | {r1['auc']:.3f} / {r1['pooled_tpr']:.3f} / {r1['cv_tpr']:.3f}({r1['cv_far']*100:4.1f}%) | "
                          f"{r2['auc']:.3f} / {r2['pooled_tpr']:.3f} / {r2['cv_tpr']:.3f}({r2['cv_far']*100:4.1f}%) | "
                          f"{r3['auc']:.3f} / {r3['pooled_tpr']:.3f} / {r3['cv_tpr']:.3f}({r3['cv_far']*100:4.1f}%)")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
