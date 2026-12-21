"""Apache-2.0 / BSD multi-object tracker, Active In-Play Pitch Gate, torso Lab color, and formation priors."""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from openpitch.pitch import project_pts

# Standard 11-a-side tactical role priors in attacking-right normalized [0..100] coordinates
ROLE_PRIORS_OPTA: Dict[str, Tuple[float, float]] = {
    "GK": (6.0, 50.0),
    "RCB": (30.0, 35.0), "LCB": (30.0, 65.0), "CB": (30.0, 50.0),
    "RB": (44.0, 14.0), "LB": (44.0, 86.0),
    "DM": (48.0, 50.0), "CM": (54.0, 50.0),
    "RCM": (56.0, 33.0), "LCM": (56.0, 67.0),
    "AM": (64.0, 50.0),
    "RW": (70.0, 16.0), "LW": (70.0, 84.0),
    "CF": (76.0, 50.0), "ST": (76.0, 50.0),
}

# Translation- and scale-invariant relative formation Z-coordinates (+x = forward, +y = left flank)
RELATIVE_ROLE_Z: Dict[str, Tuple[float, float]] = {
    "GK": (-2.4, 0.0),
    "RCB": (-1.15, -0.42), "LCB": (-1.15, +0.42), "CB": (-1.15, 0.0),
    "RB": (-0.55, -1.40), "LB": (-0.55, +1.40),
    "DM": (-0.25, 0.0), "CM": (0.05, 0.0),
    "RCM": (+0.15, -0.58), "LCM": (+0.15, +0.58),
    "AM": (+0.62, 0.0),
    "RW": (+0.85, -1.18), "LW": (+0.85, +1.18),
    "CF": (+1.28, 0.0), "ST": (+1.28, 0.0),
}


def box_point_dist_px(px: float, py: float, x1: float, y1: float, x2: float, y2: float) -> float:
    dx = max(x1 - px, 0.0, px - x2)
    dy = max(y1 - py, 0.0, py - y2)
    return float(np.hypot(dx, dy))


def rgb_to_lab_vec(rgb: Tuple[int, int, int]) -> np.ndarray:
    arr = np.array([[[rgb[2], rgb[1], rgb[0]]]], dtype=np.uint8)
    lab = cv2.cvtColor(arr, cv2.COLOR_BGR2LAB).astype(np.float32)[0, 0]
    return np.array([lab[0], lab[1], lab[2], lab[1], lab[2]], dtype=np.float32)


def extract_torso_lab(bgr: np.ndarray, box: np.ndarray) -> Optional[np.ndarray]:
    """Central jersey-chest CIELAB descriptor (excludes sleeves, shorts, and green grass pixels)."""
    h, w = bgr.shape[:2]
    x1, y1, x2, y2 = [int(round(v)) for v in box]
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    tx1, tx2 = max(0, x1 + int(0.24 * bw)), min(w, x2 - int(0.24 * bw))
    ty1, ty2 = max(0, y1 + int(0.18 * bh)), min(h, y1 + int(0.50 * bh))
    if tx2 <= tx1 + 2 or ty2 <= ty1 + 2:
        return None
    crop = bgr[ty1:ty2, tx1:tx2]
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    non_grass = ~((hsv[:, :, 0] >= 28) & (hsv[:, :, 0] <= 86) & (hsv[:, :, 1] >= 36))
    if int(np.sum(non_grass)) < 6:
        return None
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB).astype(np.float32)
    ng = lab[non_grass]
    return np.array([
        float(np.median(ng[:, 0])),
        float(np.median(ng[:, 1])),
        float(np.median(ng[:, 2])),
        float(np.percentile(ng[:, 1], 80)),
        float(np.percentile(ng[:, 2], 20)),
    ], dtype=np.float32)


class SimpleIoUTracker:
    """Zero-dependency Apache-2.0 / BSD Hungarian IoU + linear velocity multi-object tracker."""

    def __init__(self, iou_thresh: float = 0.22, max_age: int = 20, iou_thr: Optional[float] = None) -> None:
        self.iou_thr = float(iou_thr if iou_thr is not None else iou_thresh)
        self.max_age = max_age
        self.next_id = 1
        self.tracks: Dict[int, dict] = {}

    @staticmethod
    def _iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        area_a = np.maximum(0.0, a[:, 2] - a[:, 0]) * np.maximum(0.0, a[:, 3] - a[:, 1])
        area_b = np.maximum(0.0, b[:, 2] - b[:, 0]) * np.maximum(0.0, b[:, 3] - b[:, 1])
        lt = np.maximum(a[:, None, :2], b[None, :, :2])
        rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
        wh = np.maximum(0.0, rb - lt)
        inter = wh[:, :, 0] * wh[:, :, 1]
        return inter / np.maximum(1e-6, area_a[:, None] + area_b[None, :] - inter)

    def update(self, xyxy: np.ndarray, confs: np.ndarray) -> List[Tuple[np.ndarray, int, float]]:
        out: List[Tuple[np.ndarray, int, float]] = []
        tids = list(self.tracks.keys())
        if tids and len(xyxy):
            pred = np.array([self.tracks[t]["box"] + self.tracks[t]["vel"] for t in tids], dtype=np.float32)
            iou = self._iou_matrix(pred, xyxy)
            ri, ci = linear_sum_assignment(1.0 - iou)
            matched_t, matched_d = set(), set()
            for r, c in zip(ri, ci):
                if iou[r, c] >= self.iou_thr:
                    t = tids[r]
                    prev = self.tracks[t]["box"]
                    self.tracks[t]["vel"] = 0.6 * (xyxy[c] - prev) + 0.4 * self.tracks[t]["vel"]
                    self.tracks[t]["box"] = xyxy[c].copy()
                    self.tracks[t]["age"] = 0
                    matched_t.add(t)
                    matched_d.add(c)
                    out.append((xyxy[c], t, float(confs[c])))
            for t in list(self.tracks.keys()):
                if t not in matched_t:
                    self.tracks[t]["age"] += 1
                    self.tracks[t]["box"] = self.tracks[t]["box"] + self.tracks[t]["vel"] * 0.5
                    if self.tracks[t]["age"] > self.max_age:
                        del self.tracks[t]
            for c in range(len(xyxy)):
                if c not in matched_d:
                    tid = self.next_id
                    self.next_id += 1
                    self.tracks[tid] = {"box": xyxy[c].copy(), "vel": np.zeros(4, dtype=np.float32), "age": 0}
                    out.append((xyxy[c], tid, float(confs[c])))
        else:
            for t in list(self.tracks.keys()):
                self.tracks[t]["age"] += 1
                if self.tracks[t]["age"] > self.max_age:
                    del self.tracks[t]
            for c in range(len(xyxy)):
                tid = self.next_id
                self.next_id += 1
                self.tracks[tid] = {"box": xyxy[c].copy(), "vel": np.zeros(4, dtype=np.float32), "age": 0}
                out.append((xyxy[c], tid, float(confs[c])))
        return out


def filter_active_onpitch_tracks(
    ch: dict,
) -> Tuple[Dict[int, List[Tuple[int, float, float, np.ndarray]]], Dict[int, np.ndarray], int]:
    """Active In-Play Pitch Membership Gate:
    Rejects sideline stewards, linesmen, coaches, and warming-up subs while preserving
    goalkeepers inside the net, goal-line defenders, and touchline throw-in/corner takers."""
    H_seq, seg_ids, raw_players = ch["H_seq"], ch["seg_ids"], ch["raw_players"]
    raw_unclipped: Dict[int, List[Tuple[int, float, float, np.ndarray]]] = {}
    labs_by_t: Dict[int, List[np.ndarray]] = {}
    for fi, plist in enumerate(raw_players):
        Hf = H_seq[fi]
        if Hf is None or seg_ids[fi] is None:
            continue
        for p in plist:
            bx = p["box"]
            pm = project_pts(Hf, np.array([[0.5 * (bx[0] + bx[2]), bx[3]]]))[0]
            if np.all(np.isfinite(pm)) and -3.5 <= pm[0] <= 108.5 and -3.5 <= pm[1] <= 71.5:
                t = int(p["tid"])
                raw_unclipped.setdefault(t, []).append((fi, float(pm[0]), float(pm[1]), bx))
                if p.get("lab") is not None:
                    labs_by_t.setdefault(t, []).append(p["lab"])

    ball_by_f: Dict[int, List[Tuple[float, float]]] = {}
    for key_b in ("ball_cands", "ball_cands_hr"):
        for bc in ch.get(key_b, []):
            if float(bc.get("conf", 0.0)) >= 0.35:
                ball_by_f.setdefault(int(bc["frame"]), []).append((float(bc["px"]), float(bc["py"])))

    track_pts: Dict[int, List[Tuple[int, float, float, np.ndarray]]] = {}
    track_lab: Dict[int, np.ndarray] = {}
    n_dropped = 0
    for t, pts in raw_unclipped.items():
        if len(pts) < 3 or t not in labs_by_t:
            continue
        n_in = sum(
            (-0.3 <= rx <= 105.3 and -0.2 <= ry <= 68.2)
            or (29.5 <= ry <= 38.5 and (-2.5 <= rx <= 107.2))
            for _, rx, ry, _ in pts
        )
        near_ball = False
        if n_in < 4 and (n_in / float(len(pts))) < 0.10:
            for fi_p, _, _, bx_p in pts:
                for bpx, bpy in ball_by_f.get(fi_p, ()):
                    if box_point_dist_px(bpx, bpy, bx_p[0], bx_p[1], bx_p[2], bx_p[3]) <= 130.0:
                        near_ball = True
                        break
                if near_ball:
                    break
        if n_in >= 4 or (n_in / float(len(pts))) >= 0.10 or near_ball:
            track_pts[t] = [(fi_p, float(np.clip(rx, 0.0, 105.0)), float(np.clip(ry, 0.0, 68.0)), bx_p) for fi_p, rx, ry, bx_p in pts]
            track_lab[t] = np.median(np.vstack(labs_by_t[t]), axis=0)
        else:
            n_dropped += 1
    return track_pts, track_lab, n_dropped
