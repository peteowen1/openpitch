"""FIFA 105x68m pitch geometry, 29-keypoint homography, broadcast horizon guard, and multi-threaded LK optical-flow tracking."""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

# Standard 29 FIFA pitch keypoints (meters: x in [0, 105], y in [0, 68], top-left = far-left corner)
PITCH_29_METERS = np.array([
    [0.0, 0.0], [0.0, 13.84], [16.5, 13.84], [0.0, 54.16], [16.5, 54.16],
    [0.0, 24.84], [5.5, 24.84], [0.0, 43.16], [5.5, 43.16], [0.0, 68.0],
    [20.15, 34.0], [52.5, 0.0], [52.5, 68.0], [52.5, 24.85], [52.5, 43.15],
    [52.5, 34.0], [105.0, 0.0], [105.0, 13.84], [88.5, 13.84], [105.0, 54.16],
    [88.5, 54.16], [105.0, 24.84], [99.5, 24.84], [105.0, 43.16], [99.5, 43.16],
    [105.0, 68.0], [84.85, 34.0], [43.35, 34.0], [61.65, 34.0],
], dtype=np.float64)


def project_pts(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    p = np.asarray(pts, dtype=np.float64).reshape(-1, 2)
    if len(p) == 0:
        return np.zeros((0, 2), dtype=np.float64)
    q = np.column_stack((p, np.ones(len(p)))) @ H.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


def unproject_pts(H: np.ndarray, pitch_pts: np.ndarray) -> np.ndarray:
    return project_pts(np.linalg.inv(H), pitch_pts)


def fifa_to_centered(mx: float, my: float) -> Tuple[float, float]:
    """Convert FIFA meters (0..105, 0..68) -> Kloppy/SkillCorner centered meters ([-52.5..52.5], [-34..34], +y up)."""
    return round(float(mx) - 52.5, 3), round(34.0 - float(my), 3)


def fifa_to_opta(mx: float, my: float, team: str, home_code: str, home_attacks_right: bool) -> Tuple[float, float]:
    """Convert FIFA meters -> acting-team normalized [0..100] attacking-right pitch coordinates."""
    att_r = home_attacks_right if team == home_code else (not home_attacks_right)
    if att_r:
        return float(np.clip(mx / 1.05, 0.0, 100.0)), float(np.clip(100.0 - (my / 0.68), 0.0, 100.0))
    return float(np.clip(100.0 - (mx / 1.05), 0.0, 100.0)), float(np.clip(my / 0.68, 0.0, 100.0))


def _normalise(p: np.ndarray) -> np.ndarray:
    c = p - p.mean(axis=0)
    s = np.sqrt(np.mean(np.sum(c ** 2, axis=1)))
    return c / max(s, 1e-15)


def _general_position(a: np.ndarray, b: np.ndarray) -> bool:
    if len(a) < 4:
        return False
    aa, bb = _normalise(a), _normalise(b)

    def area(p: np.ndarray, ids: tuple) -> float:
        u, v, w = p[list(ids)]
        d, e = v - u, w - u
        return abs(float(d[0] * e[1] - d[1] * e[0]))

    idx_list = list(range(min(len(a), 12)))
    for ids in combinations(idx_list, 4):
        if all(area(p, tri) > 1e-4 for p in (aa, bb) for tri in combinations(ids, 3)):
            return True
    return False


def fit_checked_homography(
    kp_xy: np.ndarray,
    kp_conf: np.ndarray,
    fw: int,
    fh: int,
    conf_thr: float = 0.42,
    min_kps: int = 5,
    max_err_m: float = 1.9,
) -> Optional[Tuple[np.ndarray, float, int]]:
    """RANSAC homography from 29 pitch keypoints with physical field-of-view & orientation guards."""
    mask = (kp_conf >= conf_thr) & (kp_xy[:, 0] > 2) & (kp_xy[:, 1] > 2)
    idxs = np.where(mask)[0]
    if len(idxs) < min_kps:
        return None
    src = kp_xy[idxs].astype(np.float64)
    dst = PITCH_29_METERS[idxs].astype(np.float64)
    if np.ptp(src[:, 0]) < fw * 0.09 or np.ptp(src[:, 1]) < fh * 0.06 or not _general_position(src, dst):
        return None

    ransac_px = max(5.0, fw * 0.006)
    inv_H, inliers = cv2.findHomography(dst, src, cv2.RANSAC, ransac_px)
    if inv_H is None or inliers is None:
        return None
    n_in = int(inliers.sum())
    if n_in < min_kps or n_in / len(src) < 0.70:
        return None
    try:
        H = np.linalg.inv(inv_H)
        if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-10:
            return None
        H = H / H[2, 2]
        denom = np.column_stack((src, np.ones(len(src)))) @ H[2]
        if np.median(denom) < 0:
            H = -H
            denom = -denom
        if (denom <= 0).any() or np.linalg.det(H) <= 0:
            return None
    except np.linalg.LinAlgError:
        return None

    good = inliers.ravel().astype(bool)
    proj = project_pts(H, src[good])
    if not np.all(np.isfinite(proj)):
        return None
    err_m = float(np.median(np.linalg.norm(proj - dst[good], axis=1)))
    if not np.isfinite(err_m) or err_m > max_err_m:
        return None

    probe = np.array([
        [fw * 0.15, fh * 0.30], [fw * 0.85, fh * 0.30],
        [fw * 0.85, fh * 0.88], [fw * 0.15, fh * 0.88],
    ], dtype=np.float64)
    pm = project_pts(H, probe)
    if not np.all(np.isfinite(pm)):
        return None
    if np.min(pm[:, 0]) < -25.0 or np.max(pm[:, 0]) > 130.0 or np.min(pm[:, 1]) < -20.0 or np.max(pm[:, 1]) > 92.0:
        return None
    sx, sy = float(np.ptp(pm[:, 0])), float(np.ptp(pm[:, 1]))
    if sx < 16.0 or sx > 105.0 or sy < 14.0 or sy > 82.0:
        return None
    if pm[1, 0] <= pm[0, 0] + 8.0 or pm[2, 0] <= pm[3, 0] + 8.0:
        return None
    if pm[3, 1] <= pm[0, 1] + 5.0 or pm[2, 1] <= pm[1, 1] + 5.0:
        return None
    return H, err_m, n_in


def fit_midfield_homography(kp_xy: np.ndarray, kp_conf: np.ndarray, fw: int, fh: int) -> Optional[Tuple[np.ndarray, float, int]]:
    """Midfield fallback homography for center-circle + halfway-line frames (4+ inliers with FOV check)."""
    mask = (kp_conf >= 0.28) & (kp_xy[:, 0] > 2) & (kp_xy[:, 1] > 2)
    idxs = np.where(mask)[0]
    if len(idxs) < 4:
        return None
    src = kp_xy[idxs].astype(np.float64)
    dst = PITCH_29_METERS[idxs].astype(np.float64)
    if np.ptp(src[:, 0]) < fw * 0.09 or np.ptp(src[:, 1]) < fh * 0.06 or not _general_position(src, dst):
        return None
    inv_H, inliers = cv2.findHomography(dst, src, cv2.RANSAC, max(12.0, fw * 0.014))
    if inv_H is None or inliers is None:
        return None
    n_in = int(inliers.sum())
    if n_in < 4 or n_in / len(src) < 0.60:
        return None
    try:
        H = np.linalg.inv(inv_H)
        if not np.isfinite(H).all() or abs(H[2, 2]) < 1e-10:
            return None
        H = H / H[2, 2]
        denom = np.column_stack((src, np.ones(len(src)))) @ H[2]
        if np.median(denom) < 0:
            H = -H
            denom = -denom
        if (denom <= 0).any() or np.linalg.det(H) <= 0:
            return None
    except np.linalg.LinAlgError:
        return None
    good = inliers.ravel().astype(bool)
    proj = project_pts(H, src[good])
    err_m = float(np.median(np.linalg.norm(proj - dst[good], axis=1)))
    if not np.isfinite(err_m) or err_m > 2.6:
        return None
    probe = np.array([[fw * 0.15, fh * 0.30], [fw * 0.85, fh * 0.30], [fw * 0.85, fh * 0.88], [fw * 0.15, fh * 0.88]], dtype=np.float64)
    pm = project_pts(H, probe)
    if not np.all(np.isfinite(pm)) or np.min(pm[:, 0]) < -25.0 or np.max(pm[:, 0]) > 130.0 or np.min(pm[:, 1]) < -20.0 or np.max(pm[:, 1]) > 92.0:
        return None
    sx, sy = float(np.ptp(pm[:, 0])), float(np.ptp(pm[:, 1]))
    if sx < 16.0 or sx > 105.0 or sy < 14.0 or sy > 82.0:
        return None
    if pm[1, 0] <= pm[0, 0] + 8.0 or pm[2, 0] <= pm[3, 0] + 8.0 or pm[3, 1] <= pm[0, 1] + 5.0 or pm[2, 1] <= pm[1, 1] + 5.0:
        return None
    return H, err_m, n_in


def is_valid_broadcast_H(H: np.ndarray, fw: int, fh: int) -> bool:
    """Broadcast TV horizon guard: rejects degenerate midfield fits tilting the far touchline > ~8 deg."""
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-10:
        return False
    try:
        Hi = np.linalg.inv(H)
    except np.linalg.LinAlgError:
        return False
    if not np.isfinite(Hi).all():
        return False
    c_w = project_pts(H, np.array([[fw * 0.5, fh * 0.55]], dtype=np.float64))[0]
    if not np.all(np.isfinite(c_w)):
        return False
    mx_c = float(np.clip(c_w[0], 14.0, 91.0))

    def _proj_img(wx: float, wy: float) -> Optional[Tuple[float, float]]:
        p = Hi @ np.array([wx, wy, 1.0], dtype=np.float64)
        if not np.isfinite(p).all() or p[2] <= 1e-5:
            return None
        return float(p[0] / p[2]), float(p[1] / p[2])

    pL0, pR0 = _proj_img(mx_c - 12.0, 0.0), _proj_img(mx_c + 12.0, 0.0)
    if pL0 is None or pR0 is None or (pR0[0] - pL0[0]) < 40.0 or abs((pR0[1] - pL0[1]) / (pR0[0] - pL0[0])) > 0.14:
        return False
    pLm, pRm = _proj_img(mx_c - 12.0, 34.0), _proj_img(mx_c + 12.0, 34.0)
    if pLm is None or pRm is None or (pRm[0] - pLm[0]) < 55.0 or abs((pRm[1] - pLm[1]) / (pRm[0] - pLm[0])) > 0.16:
        return False
    pC0, pCm = _proj_img(mx_c, 0.0), _proj_img(mx_c, 34.0)
    if pC0 is None or pCm is None:
        return False
    dy_half = pCm[1] - pC0[1]
    return not (dy_half < 75.0 or dy_half > fh * 1.6 or pC0[1] < -0.45 * fh or pC0[1] > 0.78 * fh)


def _propagate_from_anchor(a: int, H_a: np.ndarray, M_step: List[np.ndarray], m: int) -> List[Optional[np.ndarray]]:
    Hs: List[Optional[np.ndarray]] = [None] * m
    Hs[a] = H_a.copy()
    for k in range(a, m - 1):
        if Hs[k] is None:
            break
        try:
            hp = Hs[k] @ np.linalg.inv(M_step[k])
            if np.isfinite(hp).all() and abs(hp[2, 2]) > 1e-10:
                Hs[k + 1] = hp / hp[2, 2]
        except np.linalg.LinAlgError:
            break
    for k in range(a, 0, -1):
        if Hs[k] is None:
            break
        hp = Hs[k] @ M_step[k - 1]
        if np.isfinite(hp).all() and abs(hp[2, 2]) > 1e-10:
            Hs[k - 1] = hp / hp[2, 2]
    return Hs


def estimate_camera_motion_halfres(
    g1_small: np.ndarray,
    g2_small: np.ndarray,
    boxes_full: np.ndarray,
    sx: float,
    sy: float,
) -> Optional[np.ndarray]:
    """Half-resolution Lucas-Kanade optical-flow homography scaled cleanly back to full frame coordinates."""
    sh, sw = g1_small.shape[:2]
    mask = np.zeros((sh, sw), dtype=np.uint8)
    mask[int(0.14 * sh) : int(0.95 * sh), int(0.02 * sw) : int(0.98 * sw)] = 255
    for bx in boxes_full:
        x1, y1 = max(0, int(bx[0] * sx) - 8), max(0, int(bx[1] * sy) - 8)
        x2, y2 = min(sw, int(bx[2] * sx) + 8), min(sh, int(bx[3] * sy) + 8)
        mask[y1:y2, x1:x2] = 0

    pts1 = cv2.goodFeaturesToTrack(g1_small, maxCorners=220, qualityLevel=0.015, minDistance=14, mask=mask)
    if pts1 is None or len(pts1) < 16:
        return None
    pts2, status, _ = cv2.calcOpticalFlowPyrLK(
        g1_small, g2_small, pts1, None, winSize=(19, 19), maxLevel=3,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 18, 0.03),
    )
    if pts2 is None or status is None:
        return None
    ok = status.ravel() == 1
    p1, p2 = pts1[ok].reshape(-1, 2), pts2[ok].reshape(-1, 2)
    if len(p1) < 12:
        return None
    M_s, inl = cv2.findHomography(p1, p2, cv2.RANSAC, 2.2)
    if M_s is None or inl is None or int(inl.sum()) < 10 or abs(M_s[2, 2]) < 1e-9 or not np.isfinite(M_s).all():
        return None
    S_mat = np.diag([sx, sy, 1.0])
    S_inv = np.diag([1.0 / sx, 1.0 / sy, 1.0])
    M_full = S_inv @ M_s @ S_mat
    return M_full / M_full[2, 2]


def solve_fast_horizon_homographies(
    small_gray: List[np.ndarray],
    raw_kfs: List[Optional[Tuple[np.ndarray, float, int]]],
    frame_boxes: List[np.ndarray],
    seg_ids: List[Optional[int]],
    fw: int,
    fh: int,
) -> Tuple[List[Optional[np.ndarray]], List[Optional[np.ndarray]], dict]:
    """Multi-threaded half-res LK optical flow + horizon-guarded consensus homography solver."""
    n = len(small_gray)
    if n == 0:
        return [], [], {"total_kfs": 0, "geom_rej": 0, "consensus_inliers": 0, "anchors": 0, "flow_fallbacks": 0}
    sh, sw = small_gray[0].shape[:2]
    sx, sy = sw / float(fw), sh / float(fh)
    gx = np.linspace(fw * 0.16, fw * 0.84, 6)
    gy = np.linspace(fh * 0.28, fh * 0.88, 4)
    cam_grid = np.array([(x, y) for y in gy for x in gx], dtype=np.float64)
    probe4 = np.array([[fw * 0.25, fh * 0.35], [fw * 0.75, fh * 0.35], [fw * 0.75, fh * 0.80], [fw * 0.25, fh * 0.80]], dtype=np.float64)

    H_out: List[Optional[np.ndarray]] = [None] * n
    M_global: List[Optional[np.ndarray]] = [None] * n
    diag = {"total_kfs": 0, "geom_rej": 0, "consensus_inliers": 0, "anchors": 0, "flow_fallbacks": 0}

    for sid in sorted({s for s in seg_ids if s is not None}):
        idxs = [i for i, s in enumerate(seg_ids) if s == sid]
        m = len(idxs)
        if m < 5:
            continue

        def _flow_pair(k_i: int) -> Optional[np.ndarray]:
            return estimate_camera_motion_halfres(small_gray[idxs[k_i]], small_gray[idxs[k_i + 1]], frame_boxes[idxs[k_i]], sx, sy)

        with ThreadPoolExecutor(max_workers=8) as ex:
            raw_Ms = list(ex.map(_flow_pair, range(m - 1)))

        M_step: List[np.ndarray] = []
        last_valid_M = np.eye(3, dtype=np.float64)
        for k, M in enumerate(raw_Ms):
            if M is None:
                diag["flow_fallbacks"] += 1
                M = last_valid_M.copy()
            else:
                last_valid_M = M.copy()
            M_step.append(M)
            M_global[idxs[k + 1]] = M.copy()

        cands = []
        for k in range(m):
            rk = raw_kfs[idxs[k]]
            if rk is not None:
                H_k, err_m, n_in = rk
                if not is_valid_broadcast_H(H_k, fw, fh):
                    diag["geom_rej"] += 1
                    continue
                quality = (n_in ** 2.6) / (err_m + 0.25)
                cands.append((k, H_k, err_m, n_in, quality))
        diag["total_kfs"] += len(cands)
        if not cands:
            continue

        cands_by_q = sorted(cands, key=lambda x: -x[4])
        best_score, best_inliers = -1.0, []
        for k_v, H_v, err_v, nin_v, q_v in cands_by_q[:18]:
            prop = _propagate_from_anchor(k_v, H_v, M_step, m)
            inl_list, vote_score = [], 0.0
            for c in cands:
                kc, Hc, errc, ninc, qc = c
                Hp = prop[kc]
                if Hp is None:
                    continue
                p_prop, p_cand = project_pts(Hp, probe4), project_pts(Hc, probe4)
                if not (np.all(np.isfinite(p_prop)) and np.all(np.isfinite(p_cand))):
                    continue
                tol_m = 4.0 + 0.045 * abs(kc - k_v)
                diff_m = float(np.median(np.linalg.norm(p_prop - p_cand, axis=1)))
                if diff_m <= tol_m:
                    inl_list.append(c)
                    vote_score += qc / (1.0 + diff_m * 0.5)
            if vote_score > best_score:
                best_score, best_inliers = vote_score, inl_list

        diag["consensus_inliers"] += len(best_inliers)
        if not best_inliers:
            continue

        anchors: Dict[int, np.ndarray] = {}
        by_bucket: Dict[int, list] = {}
        for c in best_inliers:
            by_bucket.setdefault(c[0] // 20, []).append(c)
        for b_idx in sorted(by_bucket):
            best_c = max(by_bucket[b_idx], key=lambda x: x[4])
            anchors[best_c[0]] = best_c[1]
        diag["anchors"] += len(anchors)

        H_fwd: List[Optional[np.ndarray]] = [None] * m
        d_fwd = [999999] * m
        for k in range(m):
            if k in anchors:
                H_fwd[k] = anchors[k].copy()
                d_fwd[k] = 0
            elif k > 0 and H_fwd[k - 1] is not None:
                try:
                    hp = H_fwd[k - 1] @ np.linalg.inv(M_step[k - 1])
                    if np.isfinite(hp).all() and abs(hp[2, 2]) > 1e-10:
                        H_fwd[k] = hp / hp[2, 2]
                        d_fwd[k] = d_fwd[k - 1] + 1
                except np.linalg.LinAlgError:
                    pass
        H_bwd: List[Optional[np.ndarray]] = [None] * m
        d_bwd = [999999] * m
        for k in range(m - 1, -1, -1):
            if k in anchors:
                H_bwd[k] = anchors[k].copy()
                d_bwd[k] = 0
            elif k + 1 < m and H_bwd[k + 1] is not None:
                hp = H_bwd[k + 1] @ M_step[k]
                if np.isfinite(hp).all() and abs(hp[2, 2]) > 1e-10:
                    H_bwd[k] = hp / hp[2, 2]
                    d_bwd[k] = d_bwd[k + 1] + 1

        grid_seq = np.full((m, len(cam_grid), 2), np.nan, dtype=np.float64)
        for k in range(m):
            hf, hb = H_fwd[k], H_bwd[k]
            if hf is not None and hb is not None:
                pf, pb = project_pts(hf, cam_grid), project_pts(hb, cam_grid)
                if d_fwd[k] == 0:
                    grid_seq[k] = pf
                elif d_bwd[k] == 0:
                    grid_seq[k] = pb
                else:
                    tr = d_fwd[k] / float(d_fwd[k] + d_bwd[k])
                    wb = tr * tr * (3.0 - 2.0 * tr)
                    grid_seq[k] = (1.0 - wb) * pf + wb * pb
            elif hf is not None:
                grid_seq[k] = project_pts(hf, cam_grid)
            elif hb is not None:
                grid_seq[k] = project_pts(hb, cam_grid)

        kern = np.exp(-0.5 * (np.arange(-3, 4) / 1.4) ** 2)
        for k in range(m):
            if not np.all(np.isfinite(grid_seq[k])):
                continue
            acc, wsum = np.zeros_like(grid_seq[k]), 0.0
            for dk, kw in zip(range(-3, 4), kern):
                j = k + dk
                if 0 <= j < m and np.all(np.isfinite(grid_seq[j])):
                    acc += kw * grid_seq[j]
                    wsum += kw
            H_fit, _ = cv2.findHomography(cam_grid, acc / max(wsum, 1e-9), 0)
            if H_fit is not None and abs(H_fit[2, 2]) > 1e-10 and np.isfinite(H_fit).all():
                H_out[idxs[k]] = H_fit / H_fit[2, 2]

    return H_out, M_global, diag
