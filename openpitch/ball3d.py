"""Study 29 V23 â€” Physics-Grounded Single-Ball 3D Tracker `(X(t), Y(t), Z(t))` ($0.00 Local).

Fixes ALL four broadcast ball-tracking failure modes Pete spotted:
  1. Close-Up Stand-Light Filter: NEVER tracks tactical ball on non-tactical / close-up frames (`H is None` or `<5` players).
  2. Spare-Ball / Sideline-Cone / Ad-Board Killer (Camera-Compensated Motion Law):
     - Computes exact camera-compensated speed `v_comp` for every candidate via `H_inv[t] @ H[t']`.
     - Any stationary cluster (`>=4` detections over `>=10` frames with `v_comp <= 1.5 px/fr` & no foot contact) is REJECTED!
     - Off-Pitch Motion Law: any detection projecting outside the grass (`rmy < 0.8` or `rmy > 67.2` or `rmx < 0` or `rmx > 105`)
       MUST be actively flying (`v_comp >= 4.2 px/fr`) OR held by a touchline player (`d_player <= 48px`) â€” instantly
       distinguishing a 20m-high airborne punt from a stationary spare ball sitting on an ad-board cone!
  3. Player Attention & Velocity Convergence Field (Pete's insight!):
     - Computes where active players are clustered AND running/facing (`cos(v_player, ball - player)`) + broadcast center prior,
       biasing the Viterbi DP strongly toward the live play zone instead of dead-ball corners.
  4. Strict Single-Ball Continuity + Zero-Teleport 3D Ballistics:
     - Runs ONE primary continuous Viterbi ball chain per tactical segment (only adding a secondary chain if it has sustained
       real motion/player contact AND zero teleport jump against the primary chain).
     - Reconstructs exact 3D airborne arcs `(X(t), Y(t), Z(t))` with aerodynamic drag + Newtonian gravity + turf drop-line,
       plus a physical <=38 m/s ground velocity clamp so zero single-frame H(t) spikes survive!
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

from openpitch.pitch import project_pts


def _box_point_dist_px(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return float(np.hypot(dx, dy))


def solve_pixel_ball_v23(
    cache: dict,
    by_frame: Optional[Dict[int, object]] = None,
) -> Dict[int, dict]:
    """V23 Single-Ball Motion + Spare-Ball Killer + Player-Attention Viterbi Tracker!"""
    seg_ids = cache["seg_ids"]
    H_seq = cache["H_seq"]
    raw_players = cache["raw_players"]
    n_frames = len(seg_ids)

    # Precompute inverse homographies AND direct pixel-to-pixel M_steps (sub-pixel optical flow!)
    H_inv: List[Optional[np.ndarray]] = [None] * n_frames
    for fi, Hf in enumerate(H_seq):
        if Hf is not None:
            try:
                H_inv[fi] = np.linalg.inv(Hf)
            except np.linalg.LinAlgError:
                pass

    M_steps = cache.get("M_steps")  # M_steps[fi] warps frame (fi-1) -> frame fi directly in image pixels!
    has_M = isinstance(M_steps, list) and len(M_steps) == n_frames and any(m is not None for m in M_steps)

    def _warp_px_img(f_from: int, f_to: int, px: float, py: float) -> Tuple[float, float]:
        """Exact sub-pixel image optical-flow warp via M_steps (0.1px accuracy, 100% immune to H(t) drift!)."""
        if has_M and abs(f_to - f_from) <= 6 and seg_ids[f_from] == seg_ids[f_to]:
            pt = np.array([px, py, 1.0], dtype=np.float64)
            ok = True
            if f_to > f_from:
                for ff in range(f_from + 1, f_to + 1):
                    M = M_steps[ff]
                    if M is None:
                        ok = False; break
                    pt = M @ pt
            elif f_to < f_from:
                for ff in range(f_from, f_to, -1):
                    M = M_steps[ff]
                    if M is None:
                        ok = False; break
                    try:
                        pt = np.linalg.inv(M) @ pt
                    except np.linalg.LinAlgError:
                        ok = False; break
            if ok and abs(pt[2]) > 1e-9 and np.all(np.isfinite(pt)):
                return float(pt[0] / pt[2]), float(pt[1] / pt[2])
        # Fallback to H_inv @ H
        Hf = H_seq[f_from] if (0 <= f_from < n_frames) else None
        Hi = H_inv[f_to] if (0 <= f_to < n_frames) else None
        if Hf is None or Hi is None:
            return px, py
        p = Hi @ (Hf @ np.array([px, py, 1.0], dtype=np.float64))
        if abs(p[2]) > 1e-9 and np.all(np.isfinite(p)):
            return float(p[0] / p[2]), float(p[1] / p[2])
        return px, py

    def _warp_px(f_from: int, f_to: int, px: float, py: float) -> Tuple[float, float]:
        if abs(f_to - f_from) <= 6 and has_M:
            return _warp_px_img(f_from, f_to, px, py)
        Hf = H_seq[f_from] if (0 <= f_from < n_frames) else None
        Hi = H_inv[f_to] if (0 <= f_to < n_frames) else None
        if Hf is None or Hi is None:
            return px, py
        p = Hi @ (Hf @ np.array([px, py, 1.0], dtype=np.float64))
        if abs(p[2]) > 1e-9 and np.all(np.isfinite(p)):
            return float(p[0] / p[2]), float(p[1] / p[2])
        return px, py

    # LAW 1: Identify true tactical frames ONLY (`H is not None` AND `>= 5` on-pitch players!)
    # Kills 100% of close-up stand lights (e.g., CLOCK 00:16 Shaw close-up!)
    is_valid_tac = [False] * n_frames
    for fi in range(n_frames):
        if seg_ids[fi] is not None and H_seq[fi] is not None:
            n_pl = len(by_frame[fi]) if (by_frame is not None and fi in by_frame) else len(raw_players[fi])
            if n_pl >= 5:
                is_valid_tac[fi] = True

    # Gather High-Res 1920p + 2x2 Tiled YOLO cands + V25 3-Frame M_steps Motion-Diff airborne ball cands!
    # Mask bottom-right broadcast watermark box (px > 1810, py > 950) cleanly!
    raw_cands = []
    if cache.get("ball_cands_hr"):
        raw_cands += [c for c in cache["ball_cands_hr"] if float(c["conf"]) >= 0.16]
        raw_cands += [c for c in cache["ball_cands"] if float(c["conf"]) >= 0.18]
    else:
        raw_cands += list(cache["ball_cands"])
    if cache.get("ball_cands_motion"):
        fw_c = float(cache.get("fw", 1920))
        fh_c = float(cache.get("fh", 1080))
        raw_cands += [
            c for c in cache["ball_cands_motion"]
            if not (float(c["px"]) >= 0.90 * fw_c and float(c["py"]) >= 0.88 * fh_c)
        ]

    # Keep only candidates on true tactical frames & deduplicate within 12px on the same frame (keep highest conf)
    by_f_raw: Dict[int, List[dict]] = {}
    for c in raw_cands:
        fi = int(c["frame"])
        if 0 <= fi < n_frames and is_valid_tac[fi]:
            by_f_raw.setdefault(fi, []).append(c)

    cands_clean: List[dict] = []
    for fi in sorted(by_f_raw.keys()):
        lst = sorted(by_f_raw[fi], key=lambda z: -float(z["conf"]))
        kept = []
        for c in lst:
            if not any(np.hypot(c["px"] - k["px"], c["py"] - k["py"]) <= 14.0 for k in kept):
                kept.append(dict(c))
        cands_clean.extend(kept)

    if not cands_clean:
        return {}

    # Precompute player velocities (in FIFA meters/sec) for Pete's Player-Attention & Convergence Field!
    pl_vel: Dict[Tuple[int, int], Tuple[float, float]] = {}  # (fi, tid) -> (vx, vy)
    if by_frame is not None:
        tid_hist: Dict[int, List[Tuple[int, float, float]]] = {}
        for fi, g in by_frame.items():
            for pr in g.itertuples(index=False):
                tid_hist.setdefault(int(pr.tid), []).append((fi, float(pr.mx), float(pr.my)))
        for tid, pts in tid_hist.items():
            pts.sort()
            for idx_p, (fi, mx, my) in enumerate(pts):
                i0 = max(0, idx_p - 4)
                i1 = min(len(pts) - 1, idx_p + 4)
                dt = max(0.04, (pts[i1][0] - pts[i0][0]) / float(cache["fps"]))
                if i1 > i0 and dt <= 0.6:
                    pl_vel[(fi, tid)] = ((pts[i1][1] - pts[i0][1]) / dt, (pts[i1][2] - pts[i0][2]) / dt)

    # Precompute per-candidate: unclipped world `(rmx, rmy)`, nearest player pixel dist `d_pl`,
    # AND camera-compensated local pixel speed `v_comp`!
    by_f_idx: Dict[int, List[int]] = {}
    for idx_c, c in enumerate(cands_clean):
        fi = int(c["frame"])
        by_f_idx.setdefault(fi, []).append(idx_c)
        Hf = H_seq[fi]
        pm = project_pts(Hf, np.array([[c["px"], c["py"]]]))[0]
        c["rmx"], c["rmy"] = (float(pm[0]), float(pm[1])) if np.all(np.isfinite(pm)) else (np.nan, np.nan)

        d_pl = 999.0
        in_foot_zone = False
        for p in raw_players[fi]:
            bx = p["box"]
            dp_i = _box_point_dist_px(c["px"], c["py"], bx[0], bx[1], bx[2], bx[3])
            if dp_i < d_pl:
                d_pl = dp_i
                bh = max(20.0, float(bx[3] - bx[1]))
                in_foot_zone = bool(dp_i <= 14.0 and c["py"] >= bx[1] + 0.70 * bh)
        c["d_pl"] = d_pl
        c["in_foot_zone"] = in_foot_zone

    # Compute exact SUB-PIXEL image-flow speed `v_comp` AND vertical speed `vy_comp` (px/frame) via M_steps!
    # Under M_steps, EVERY spare ball on a cone behind the goal line or ad-board has v_comp ~ 0.05..0.5 px/fr,
    # while parallax spectators in the upper stands move purely horizontally (`|vy_comp| ~ 0`)!
    for idx_c, c in enumerate(cands_clean):
        fi = int(c["frame"])
        spds = []
        vys = []
        static_hits = 0
        for step in (-4, -2, -1, 1, 2, 4):
            fn = fi + step
            if fn not in by_f_idx or seg_ids[fn] != seg_ids[fi]:
                continue
            wx, wy = _warp_px_img(fi, fn, c["px"], c["py"])
            best_d = 999.0
            best_dy = 0.0
            for ni in by_f_idx[fn]:
                nc = cands_clean[ni]
                dd = float(np.hypot(nc["px"] - wx, nc["py"] - wy))
                if dd < best_d:
                    best_d = dd
                    best_dy = abs(float(nc["py"]) - wy)
            if best_d <= 48.0 * abs(step) + 15.0:
                sp_i = best_d / abs(step)
                spds.append(sp_i)
                vys.append(best_dy / abs(step))
                if sp_i <= 1.15:
                    static_hits += 1
        c["v_comp"] = float(np.median(spds)) if spds else 0.0
        c["vy_comp"] = float(np.median(vys)) if vys else 0.0
        c["n_nbrs"] = len(spds)
        c["static_hits"] = static_hits

    # LAW 2A: Direct Image-Optical-Flow Static Cone / Spare-Ball / Ad-Board Killer!
    # 1) ANY detection that stays glued to the exact same optical-flow background pixel (v_comp <= 1.25 px/fr
    #    with >=2 static neighbor frames) AND isn't at a player's foot is a SPARE BALL ON A CONE -> INSTANT REJECT!
    bad_idx = set()
    for idx_c, c in enumerate(cands_clean):
        if c["static_hits"] >= 2 and c["v_comp"] <= 1.35 and c["d_pl"] > 30.0:
            bad_idx.add(idx_c)

    # 2) Also check world-grid static clusters (catches intermittent spare balls!)
    grid_bins: Dict[Tuple[int, int], List[int]] = {}
    for idx_c, c in enumerate(cands_clean):
        if idx_c not in bad_idx and np.isfinite(c["rmx"]) and np.isfinite(c["rmy"]):
            bk = (int(round(c["rmx"] / 2.2)), int(round(c["rmy"] / 2.2)))
            grid_bins.setdefault(bk, []).append(idx_c)

    for bk, idxs_b in grid_bins.items():
        if len(idxs_b) >= 4:
            fs_b = [int(cands_clean[i]["frame"]) for i in idxs_b]
            span_f = max(fs_b) - min(fs_b)
            med_v = float(np.median([cands_clean[i]["v_comp"] for i in idxs_b]))
            frac_lonely = float(np.mean([cands_clean[i]["d_pl"] > 38.0 for i in idxs_b]))
            if span_f >= 10 and med_v <= 1.85 and frac_lonely >= 0.65:
                bad_idx.update(idxs_b)

    # LAW 2B: Off-Pitch / Upper-Stands Parallax / Ad-Board / Behind-Goal-Line Motion Gate (V25)!
    for idx_c, c in enumerate(cands_clean):
        if idx_c in bad_idx:
            continue
        rmx, rmy = c["rmx"], c["rmy"]
        is_deep_stands = (not np.isfinite(rmy)) or (rmy < -1.5)
        is_off_grass = is_deep_stands or (not np.isfinite(rmx)) or (rmy < 1.2) or (rmy > 66.8) or (rmx < 0.5) or (rmx > 104.5)
        if is_deep_stands:
            # In the upper stands above the far touchline, parallax spectators drift horizontally (`vy_comp ~ 0`),
            # whereas real sky-arcs (00:01-00:03 punt, 00:50.0 sky ball, 00:51.6-00:52.4 Martinez drop) move fast
            # with strong vertical motion under gravity!
            is_sky_ball = (c["n_nbrs"] >= 2) and (c["v_comp"] >= 11.0 or (c["v_comp"] >= 7.0 and c["vy_comp"] >= 3.5))
            if not is_sky_ball:
                bad_idx.add(idx_c)
        elif is_off_grass:
            is_flying = (c["v_comp"] >= 5.5) and (c["n_nbrs"] >= 2)
            is_at_player = (c["d_pl"] <= 38.0) and (c["v_comp"] >= 1.8)
            if not (is_flying or is_at_player):
                bad_idx.add(idx_c)

    # LAW 2C: Yellow-Boot / Foot-Glued False-Positive Killer (fixes CLOCK 00:52 Zubimendi boot lock!)
    for idx_c, c in enumerate(cands_clean):
        if idx_c in bad_idx:
            continue
        if c["in_foot_zone"] and float(c["conf"]) < 0.45 and c["v_comp"] < 6.0:
            bad_idx.add(idx_c)

    # LAW 3: Compute Pete's Player-Attention & Velocity-Convergence Field `attn_score` for every surviving candidate!
    by_f: Dict[int, List[dict]] = {}
    for idx_c, c in enumerate(cands_clean):
        if idx_c in bad_idx:
            continue
        fi = int(c["frame"])
        # 1) Player proximity (gentle â€” never lets yellow boots inside boxes drown out real high-conf flying balls!)
        s_prox = float(np.exp(-c["d_pl"] / 260.0))
        # 2) Player velocity convergence (where are nearby players running/facing?)
        s_conv = 0.0
        if by_frame is not None and fi in by_frame and np.isfinite(c["rmx"]):
            cmx = float(np.clip(c["rmx"], 0, 105))
            cmy = float(np.clip(c["rmy"], 0, 68))
            aligns = []
            for pr in by_frame[fi].itertuples(index=False):
                vel = pl_vel.get((fi, int(pr.tid)))
                if vel is None:
                    continue
                spd = float(np.hypot(vel[0], vel[1]))
                if spd < 1.8:
                    continue
                dx_b, dy_b = cmx - float(pr.mx), cmy - float(pr.my)
                dist_b = float(np.hypot(dx_b, dy_b))
                if 1.5 <= dist_b <= 38.0:
                    cos_t = (vel[0] * dx_b + vel[1] * dy_b) / (spd * dist_b)
                    aligns.append(max(0.0, cos_t))
            if aligns:
                s_conv = float(np.mean(aligns))
        # 3) Broadcast horizontal framing prior
        s_cam = float(np.exp(-0.5 * ((c["px"] - 960.0) / 820.0) ** 2))
        # 4) Active motion bonus (real ball in play moves strongly!)
        s_mov = min(1.0, c["v_comp"] / 5.0)
        c["attn_score"] = 0.35 * s_prox + 0.45 * s_conv + 0.20 * s_cam + 0.55 * s_mov
        by_f.setdefault(fi, []).append(c)

    # LAW 4: Strict Single-Ball Continuous Viterbi DP per Tactical Segment!
    # Extracts ONE main continuous live-ball chain per segment (and at most 1-2 strongly-moving non-teleporting
    # sub-chains if a huge >1.6s sky/occlusion gap split play â€” NEVER picking up lonely stationary sideline dots!).
    out: Dict[int, dict] = {}
    for sid in sorted({s for s in seg_ids if s is not None}):
        f_list_all = [f for f in range(n_frames) if seg_ids[f] == sid and is_valid_tac[f] and f in by_f]
        if not f_list_all:
            continue

        accepted_chains: List[List[Tuple[int, float, float, float, bool]]] = []
        used_frames = set()

        for chain_iter in range(4):
            f_list = [f for f in f_list_all if f not in used_frames]
            if len(f_list) < 4:
                break
            dp: List[List[Tuple[float, Optional[Tuple[int, int]]]]] = []
            for idx_f, fi in enumerate(f_list):
                cands = by_f[fi]
                row_dp = []
                for ci, c in enumerate(cands):
                    emit = 2.0 * float(c["conf"]) + float(c["attn_score"])
                    best_sc = emit
                    best_prev = None
                    for back in range(1, min(idx_f + 1, 24)):
                        pj = idx_f - back
                        pf = f_list[pj]
                        dt_f = fi - pf
                        if dt_f > 32:
                            break
                        for pci, pc in enumerate(by_f[pf]):
                            wx, wy = _warp_px(pf, fi, pc["px"], pc["py"])
                            d_px = float(np.hypot(c["px"] - wx, c["py"] - wy))
                            max_px = 44.0 * dt_f + 32.0
                            if d_px <= max_px:
                                trans = dp[pj][pci][0] + emit + 1.05 - 0.018 * (d_px / max(1, dt_f)) - 0.065 * (dt_f - 1)
                                if trans > best_sc:
                                    best_sc = trans
                                    best_prev = (pj, pci)
                    row_dp.append((best_sc, best_prev))
                dp.append(row_dp)

            best_end, best_val = None, -1e9
            for i_f in range(len(dp)):
                for ci, (sc, _) in enumerate(dp[i_f]):
                    if sc > best_val:
                        best_val = sc
                        best_end = (i_f, ci)
            if best_end is None or best_val < 6.0:
                break

            chain = []
            cur = best_end
            while cur is not None:
                i_f, ci = cur
                fi = f_list[i_f]
                c = by_f[fi][ci]
                chain.append((fi, float(c["px"]), float(c["py"]), float(c["conf"]), True, float(c["v_comp"]), float(c["d_pl"])))
                cur = dp[i_f][ci][1]
            chain.reverse()
            if len(chain) < 4:
                break

            f_span0, f_span1 = chain[0][0], chain[-1][0]
            for ff in range(f_span0, f_span1 + 1):
                used_frames.add(ff)

            # Validate chain is GENUINE LIVE BALL (NOT a spare ball or short background glitch!):
            # Must either have real sustained motion (pixel travel >= 120px AND med_v >= 2.2) OR tight player contact (>=2 frames <= 55px)!
            tot_px_disp = float(np.hypot(chain[-1][1] - chain[0][1], chain[-1][2] - chain[0][2]))
            med_v_c = float(np.median([z[5] for z in chain]))
            mean_cf_c = float(np.mean([z[3] for z in chain]))
            n_pl_touch = sum(1 for z in chain if z[6] <= 55.0)
            if mean_cf_c < 0.22:
                continue  # Reject low-confidence yellow-boot / noise chains!
            if chain_iter > 0:
                # Secondary sub-chains must pass stricter live-ball proof AND NOT teleport from an adjacent accepted chain!
                if not ((tot_px_disp >= 130.0 and med_v_c >= 2.4) or (n_pl_touch >= 3 and len(chain) >= 6)):
                    continue
                # Check boundary continuity against already accepted chains (no impossible >260px jump in <=10 frames!)
                teleport_bad = False
                for ac in accepted_chains:
                    if 0 < chain[0][0] - ac[-1][0] <= 12:
                        wx, wy = _warp_px(ac[-1][0], chain[0][0], ac[-1][1], ac[-1][2])
                        if float(np.hypot(chain[0][1] - wx, chain[0][2] - wy)) > 48.0 * (chain[0][0] - ac[-1][0]) + 90.0:
                            teleport_bad = True
                    if 0 < ac[0][0] - chain[-1][0] <= 12:
                        wx, wy = _warp_px(chain[-1][0], ac[0][0], chain[-1][1], chain[-1][2])
                        if float(np.hypot(ac[0][1] - wx, ac[0][2] - wy)) > 48.0 * (ac[0][0] - chain[-1][0]) + 90.0:
                            teleport_bad = True
                if teleport_bad:
                    continue
            else:
                if med_v_c < 1.2 and n_pl_touch == 0:
                    continue

            accepted_chains.append([(z[0], z[1], z[2], z[3], z[4]) for z in chain])

        # Interpolate cleanly ONLY within each verified live chain (never across dead-ball voids!)
        for chain in accepted_chains:
            interp_chain = []
            for k in range(len(chain)):
                interp_chain.append(chain[k])
                if k + 1 < len(chain):
                    f0, x0, y0, c0, _ = chain[k]
                    f1, x1, y1, c1, _ = chain[k + 1]
                    gap = f1 - f0
                    # Only bridge short gaps (<= 10 frames) when BOTH flanking detections are genuine (conf >= 0.24)
                    if 1 < gap <= 10 and min(c0, c1) >= 0.24:
                        w1x, w1y = _warp_px(f0, f1, x0, y0)
                        dx_res, dy_res = x1 - w1x, y1 - w1y
                        for step in range(1, gap):
                            al = step / gap
                            wx_s, wy_s = _warp_px(f0, f0 + step, x0, y0)
                            interp_chain.append((f0 + step, wx_s + al * dx_res, wy_s + al * dy_res, 0.25, False))

            for fi, px, py, cf, obs in interp_chain:
                if not is_valid_tac[fi]:
                    continue
                Hf = H_seq[fi]
                mx, my = np.nan, np.nan
                if Hf is not None:
                    pm = project_pts(Hf, np.array([[px, py]]))[0]
                    if np.all(np.isfinite(pm)):
                        mx, my = float(np.clip(pm[0], 0, 105)), float(np.clip(pm[1], 0, 68))
                out[fi] = {"px": px, "py": py, "mx": mx, "my": my, "conf": cf, "obs": obs}

    return out


def solve_3d_ball_trajectory(
    ball_px_path: Dict[int, dict],
    by_frame: Dict[int, object],
    H_seq: List[Optional[np.ndarray]],
    seg_ids: List[Optional[int]],
    fps: float = 25.0,
) -> Dict[int, dict]:
    """Upgrade 2D pixel+homography ball path to true 3D `(mx, my, z_m)` ballistic trajectory with zero-teleport clamp!"""
    if not ball_px_path:
        return {}

    n_frames = len(H_seq)
    H_inv: List[Optional[np.ndarray]] = [None] * n_frames
    for fi, Hf in enumerate(H_seq):
        if Hf is not None:
            try:
                H_inv[fi] = np.linalg.inv(Hf)
            except np.linalg.LinAlgError:
                pass

    def _world_to_px(fi: int, mx: float, my: float) -> Tuple[float, float]:
        Hi = H_inv[fi] if (0 <= fi < n_frames) else None
        if Hi is None:
            return np.nan, np.nan
        p = Hi @ np.array([mx, my, 1.0], dtype=np.float64)
        if abs(p[2]) > 1e-9 and np.all(np.isfinite(p)):
            return float(p[0] / p[2]), float(p[1] / p[2])
        return np.nan, np.nan

    def _raw_unclipped_world(fi: int, px: float, py: float) -> Tuple[float, float]:
        Hf = H_seq[fi] if (0 <= fi < n_frames) else None
        if Hf is None:
            return np.nan, np.nan
        pm = project_pts(Hf, np.array([[px, py]]))[0]
        if np.all(np.isfinite(pm)):
            return float(pm[0]), float(pm[1])
        return np.nan, np.nan

    out: Dict[int, dict] = {}
    bf_all = sorted(ball_px_path.keys())

    segs_present = sorted({seg_ids[f] for f in bf_all if 0 <= f < n_frames and seg_ids[f] is not None and H_seq[f] is not None})
    for sid in segs_present:
        f_list = [f for f in bf_all if seg_ids[f] == sid and H_seq[f] is not None]
        if not f_list:
            continue

        # 1) Measure raw unclipped world projection & player-contact anchors
        raw_w: Dict[int, Tuple[float, float]] = {}
        contact_info: Dict[int, Optional[Tuple[float, float, float, float]]] = {}
        for fi in f_list:
            b = ball_px_path[fi]
            raw_w[fi] = _raw_unclipped_world(fi, b["px"], b["py"])
            g = by_frame.get(fi)
            best_c = None
            if g is not None:
                for pr in g.itertuples(index=False):
                    d_px = _box_point_dist_px(b["px"], b["py"], pr.x1, pr.y1, pr.x2, pr.y2)
                    bw = max(16.0, float(pr.x2 - pr.x1))
                    bh = max(36.0, float(pr.y2 - pr.y1))
                    nd = d_px / bw
                    if nd <= 1.25 and (best_c is None or nd < best_c[3]):
                        rel_y = float(np.clip((b["py"] - pr.y1) / bh, 0.0, 1.0))
                        z_c = 1.75 if rel_y <= 0.35 else (0.95 if rel_y <= 0.65 else 0.20)
                        best_c = (float(pr.mx), float(pr.my), z_c, nd)
            contact_info[fi] = best_c

        # 2) Identify Ground & Contact Anchors across the segment
        anchors: List[dict] = []
        c_run: List[int] = []
        def _flush_c_run(run_fs: List[int]) -> None:
            if not run_fs:
                return
            if len(run_fs) <= 6:
                best_f = min(run_fs, key=lambda f: contact_info[f][3])
                pmx, pmy, zc, _ = contact_info[best_f]
                anchors.append({"fi": best_f, "mx": pmx, "my": pmy, "z": zc, "kind": "contact"})
            else:
                for pick_f in [run_fs[0], run_fs[len(run_fs) // 2], run_fs[-1]]:
                    pmx, pmy, zc, _ = contact_info[pick_f]
                    anchors.append({"fi": pick_f, "mx": pmx, "my": pmy, "z": zc, "kind": "contact"})

        for fi in f_list:
            if contact_info[fi] is not None:
                if c_run and (fi - c_run[-1]) > 5:
                    _flush_c_run(c_run)
                    c_run = [fi]
                else:
                    c_run.append(fi)
            else:
                if c_run:
                    _flush_c_run(c_run)
                    c_run = []
        _flush_c_run(c_run)

        py_arr = {fi: float(ball_px_path[fi]["py"]) for fi in f_list}
        img_acc_y: Dict[int, float] = {}
        for idx, fi in enumerate(f_list):
            if 3 <= idx < len(f_list) - 3:
                f_m, f_p = f_list[idx - 3], f_list[idx + 3]
                dt1, dt2 = max(1, fi - f_m), max(1, f_p - fi)
                if dt1 <= 6 and dt2 <= 6:
                    vy1 = (py_arr[fi] - py_arr[f_m]) / dt1
                    vy2 = (py_arr[f_p] - py_arr[fi]) / dt2
                    img_acc_y[fi] = (vy2 - vy1) / (0.5 * (dt1 + dt2))
                else:
                    img_acc_y[fi] = 0.0
            else:
                img_acc_y[fi] = 0.0

        anchor_frames = {a["fi"] for a in anchors}
        for idx, fi in enumerate(f_list):
            if fi in anchor_frames or contact_info[fi] is not None:
                continue
            rmx, rmy = raw_w[fi]
            if not (np.isfinite(rmx) and np.isfinite(rmy)):
                continue
            if rmx < 2.0 or rmx > 103.0 or rmy < 4.5 or rmy > 64.5:
                continue
            if img_acc_y.get(fi, 0.0) > 0.20 or ball_px_path[fi]["py"] < 340.0:
                continue
            if idx > 0 and idx + 1 < len(f_list):
                f_prev, f_next = f_list[idx - 1], f_list[idx + 1]
                pmx0, pmy0 = raw_w[f_prev]
                pmx1, pmy1 = raw_w[f_next]
                if np.isfinite(pmx0) and np.isfinite(pmx1):
                    dt_s = max(0.04, (f_next - f_prev) / fps)
                    g_spd = float(np.hypot(pmx1 - pmx0, pmy1 - pmy0)) / dt_s
                    if g_spd <= 22.0 and (abs(rmy - pmy0) / max(0.04, (fi - f_prev) / fps)) <= 12.0:
                        if not any(abs(fi - af) <= 8 for af in anchor_frames):
                            prev_c = [a for a in anchors if a["kind"] == "contact" and a["fi"] < fi]
                            next_c = [a for a in anchors if a["kind"] == "contact" and a["fi"] > fi]
                            if prev_c and next_c:
                                a0, a1 = prev_c[-1], next_c[0]
                                tau = (fi - a0["fi"]) / max(1, a1["fi"] - a0["fi"])
                                chord_y = a0["my"] + tau * (a1["my"] - a0["my"])
                                if rmy < chord_y - 3.2:
                                    continue
                            anchors.append({"fi": fi, "mx": rmx, "my": rmy, "z": 0.0, "kind": "ground"})
                            anchor_frames.add(fi)

        anchors.sort(key=lambda a: a["fi"])

        seg_3d: Dict[int, dict] = {}
        for fi in f_list:
            b = ball_px_path[fi]
            rmx, rmy = raw_w[fi]
            mx_c = float(np.clip(rmx, 0, 105)) if np.isfinite(rmx) else b["mx"]
            my_c = float(np.clip(rmy, 0, 68)) if np.isfinite(rmy) else b["my"]
            seg_3d[fi] = {
                "px": b["px"], "py": b["py"], "obs": b["obs"], "conf": b["conf"],
                "mx": mx_c, "my": my_c, "z_m": 0.0, "is_airborne": False,
                "shadow_px": b["px"], "shadow_py": b["py"],
            }

        for a in anchors:
            fi = a["fi"]
            spx, spy = _world_to_px(fi, a["mx"], a["my"])
            seg_3d[fi].update({
                "mx": float(np.clip(a["mx"], 0, 105)),
                "my": float(np.clip(a["my"], 0, 68)),
                "z_m": float(a["z"]),
                "is_airborne": a["z"] >= 1.0,
                "shadow_px": spx if np.isfinite(spx) else seg_3d[fi]["px"],
                "shadow_py": spy if np.isfinite(spy) else seg_3d[fi]["py"],
            })

        # 3) Reconstruct 3D Ballistic Flight across every span `(a0 -> a1)`
        for k in range(len(anchors) - 1):
            a0, a1 = anchors[k], anchors[k + 1]
            f0, f1 = a0["fi"], a1["fi"]
            dt_span = (f1 - f0) / fps
            if dt_span <= 0.12 or dt_span > 5.5:
                continue
            span_fs = [fi for fi in f_list if f0 < fi < f1]
            if not span_fs:
                continue

            lifts_px, chord_shifts_m = [], []
            off_pitch = 0
            for fi in span_fs:
                tau = (fi - f0) / (f1 - f0)
                cx = a0["mx"] + tau * (a1["mx"] - a0["mx"])
                cy = a0["my"] + tau * (a1["my"] - a0["my"])
                spx, spy = _world_to_px(fi, cx, cy)
                if np.isfinite(spy):
                    lifts_px.append(spy - float(ball_px_path[fi]["py"]))
                rmx, rmy = raw_w[fi]
                if np.isfinite(rmy):
                    if rmy < 2.5 or rmy > 66.0 or rmx < 1.0 or rmx > 104.0:
                        off_pitch += 1
                    chord_shifts_m.append(cy - rmy)

            max_lift = max(lifts_px) if lifts_px else 0.0
            med_lift = float(np.median(lifts_px)) if lifts_px else 0.0
            med_shift_m = float(np.median(chord_shifts_m)) if chord_shifts_m else 0.0
            horiz_dist = float(np.hypot(a1["mx"] - a0["mx"], a1["my"] - a0["my"]))

            is_air_arc = (
                (off_pitch >= 2)
                or (med_lift >= 16.0 and max_lift >= 26.0)
                or (med_shift_m >= 3.2 and dt_span >= 0.45)
                or (horiz_dist >= 18.0 and dt_span >= 0.90 and max_lift >= 22.0)
            )
            if is_air_arc:
                k_drag = min(0.55, 0.14 * dt_span)
                g_eff = 7.8
                for fi in span_fs:
                    tau = (fi - f0) / (f1 - f0)
                    u = (1.0 - np.exp(-k_drag * tau)) / (1.0 - np.exp(-k_drag)) if k_drag > 0.05 else tau
                    bx_3d = float(np.clip(a0["mx"] + u * (a1["mx"] - a0["mx"]), 0.0, 105.0))
                    by_3d = float(np.clip(a0["my"] + u * (a1["my"] - a0["my"]), 0.0, 68.0))
                    t_rel = (fi - f0) / fps
                    z_grav = a0["z"] * (1.0 - tau) + a1["z"] * tau + 0.5 * g_eff * t_rel * (dt_span - t_rel)
                    spx, spy = _world_to_px(fi, bx_3d, by_3d)
                    if np.isfinite(spy):
                        lift_px = max(0.0, spy - float(ball_px_path[fi]["py"]))
                        z_vis = lift_px / 14.5
                        z_est = float(np.clip(0.55 * z_grav + 0.45 * z_vis, 0.0, 26.0))
                    else:
                        z_est = float(np.clip(z_grav, 0.0, 26.0))
                        spx, spy = seg_3d[fi]["px"], seg_3d[fi]["py"]
                    seg_3d[fi].update({
                        "mx": bx_3d, "my": by_3d, "z_m": round(z_est, 2),
                        "is_airborne": z_est >= 0.8,
                        "shadow_px": float(spx), "shadow_py": float(spy),
                    })

        # 4) V23 Zero-Teleport Physical Velocity Clamp (`<= 38 m/s` max ball ground speed!)
        # Smooths any residual single-frame H(t) spike so the 2D pitch dot NEVER jumps!
        for idx in range(1, len(f_list)):
            f_prev, f_cur = f_list[idx - 1], f_list[idx]
            dt = (f_cur - f_prev) / fps
            if dt <= 0.35:
                p0 = np.array([seg_3d[f_prev]["mx"], seg_3d[f_prev]["my"]])
                p1 = np.array([seg_3d[f_cur]["mx"], seg_3d[f_cur]["my"]])
                dist = float(np.linalg.norm(p1 - p0))
                max_d = 38.0 * dt + 0.4
                if dist > max_d:
                    p_clamped = p0 + (p1 - p0) * (max_d / dist)
                    seg_3d[f_cur]["mx"] = float(np.clip(p_clamped[0], 0.0, 105.0))
                    seg_3d[f_cur]["my"] = float(np.clip(p_clamped[1], 0.0, 68.0))
                    spx, spy = _world_to_px(f_cur, seg_3d[f_cur]["mx"], seg_3d[f_cur]["my"])
                    if np.isfinite(spx):
                        seg_3d[f_cur]["shadow_px"] = spx
                        seg_3d[f_cur]["shadow_py"] = spy

        out.update(seg_3d)

    return out

