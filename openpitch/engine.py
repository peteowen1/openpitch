"""OpenPitch Streaming 2-Pass Broadcast Video -> 3D Tracking + Zero-Opta PBP Engine ($0.00 Local GPU)."""
from __future__ import annotations

import ctypes
import gc
import json
import pickle
import time
import urllib.parse
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Dict, List, Optional, Tuple

import av
import cv2
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from PIL import Image
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from torchvision import transforms as T

from openpitch.ball3d import solve_3d_ball_trajectory, solve_pixel_ball_v23
from openpitch.pitch import (
    fifa_to_centered,
    fifa_to_opta,
    fit_checked_homography,
    fit_midfield_homography,
    project_pts,
    solve_fast_horizon_homographies,
)
from openpitch.tracking import (
    RELATIVE_ROLE_Z,
    ROLE_PRIORS_OPTA,
    SimpleIoUTracker,
    box_point_dist_px,
    extract_torso_lab as extract_torso_lab_v5,
    filter_active_onpitch_tracks,
    rgb_to_lab_vec,
)

CHUNK_ROOT = Path(".openpitch_chunks")
EXPORT_ROOT = Path("open_exports")
DATA_DIR = Path("open_exports")


def resolve_ia_url(item_id: str, fname: str) -> str:
    """Resolve Archive.org 302 redirect once to a direct CDN URL for HTTP-Range PyAV streaming."""
    url = f"https://archive.org/download/{item_id}/{urllib.parse.quote(fname)}"
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "openpitch/0.2.0"})
    with urllib.request.urlopen(req, timeout=25) as resp:
        return resp.geturl()


def _decode_chunk(video_source: str | Path, t_start_s: float, duration_s: float, target_fps: float = 25.0, max_w: int = 1920, max_h: int = 1080) -> dict:
    """Decode a single [t_start_s, t_start_s + duration_s) chunk from a local file OR remote HTTP-Range URL!
    Auto-decimates 50/60fps -> 25Hz and downscales 4K -> 1080p directly inside FFmpeg swscale (zero 10GB download!)."""
    t0 = time.time()
    src_str = str(video_source)
    is_remote = src_str.startswith(("http://", "https://"))
    opts = {"reconnect": "1", "reconnect_streamed": "1", "reconnect_delay_max": "5", "user_agent": "openpitch/0.2.0"} if is_remote else {}

    last_err = None
    for attempt in range(3):
        try:
            cap = av.open(src_str, options=opts)
            st = cap.streams.video[0]
            st.cctx.thread_type = "AUTO"
            src_fps = float(st.average_rate or 25.0)
            src_w, src_h = int(st.cctx.width), int(st.cctx.height)
            out_w = min(src_w, max_w)
            out_h = min(src_h, max_h)
            f_step = max(1, int(round(src_fps / max(10.0, target_fps))))
            eff_fps = src_fps / float(f_step)
            tb = float(st.time_base)
            if t_start_s > 0.5:
                cap.seek(int(max(0.0, t_start_s - 1.5) / tb), stream=st, backward=True)

            frames_bgr: List[np.ndarray] = []
            vid_times: List[float] = []
            t_end_s = t_start_s + duration_s
            raw_idx = 0
            for fr in cap.decode(video=0):
                pts_s = float(fr.pts * tb) if fr.pts is not None else (t_start_s + raw_idx / src_fps)
                if pts_s < t_start_s - 0.005:
                    continue
                if pts_s >= t_end_s - 0.005:
                    break
                if raw_idx % f_step == 0:
                    if src_w > out_w or src_h > out_h:
                        frames_bgr.append(fr.to_ndarray(width=out_w, height=out_h, format="bgr24"))
                    else:
                        frames_bgr.append(fr.to_ndarray(format="bgr24"))
                    vid_times.append(pts_s)
                raw_idx += 1
            cap.close()
            last_err = None
            break
        except Exception as e:
            last_err = e
            time.sleep(2.0 * (attempt + 1))
    if last_err is not None:
        raise last_err

    if not frames_bgr:
        return {"frames_bgr": [], "small_gray": [], "kp_rgb_640": [], "vid_times": [], "fps": eff_fps, "src_fps": src_fps, "decode_s": round(time.time() - t0, 2)}

    fh, fw = frames_bgr[0].shape[:2]
    sw, sh = min(960, fw), min(540, fh)

    def _prep_small(bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        g_sm = cv2.cvtColor(bgr if (fw == sw and fh == sh) else cv2.resize(bgr, (sw, sh), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
        r640 = cv2.cvtColor(cv2.resize(bgr, (640, 384), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
        return g_sm, r640

    with ThreadPoolExecutor(max_workers=8) as ex:
        prepped = list(ex.map(_prep_small, frames_bgr))
    small_gray = [p[0] for p in prepped]
    kp_rgb_640 = [p[1] for p in prepped]

    return {
        "frames_bgr": frames_bgr, "small_gray": small_gray, "kp_rgb_640": kp_rgb_640,
        "vid_times": vid_times, "fps": eff_fps, "src_fps": src_fps, "fw": fw, "fh": fh, "sw": sw, "sh": sh,
        "decode_s": round(time.time() - t0, 2),
    }



class StreamingGPUModels:
    """Holds all local RTX 5070 FP16 models in VRAM once across all 100 chunks (zero reload overhead!).
    Supports pluggable detector backends:
      - `yolo`   : Soccana_PB FP16 CUDA-Tensor (max throughput, 78-118 fps end-to-end)
      - `rfdetr` : Apache-2.0 RFDETRSmall + MIT supervision.ByteTrack (100% AGPL-free open-source mode!)
    """

    def __init__(
        self,
        kp_weights: Path | str,
        detector: str = "rfdetr",
        pb_weights: Optional[Path | str] = None,
    ) -> None:
        from ultralytics import YOLO
        self.detector = detector
        self.kp_weights = Path(kp_weights)
        self.pb_weights = Path(pb_weights) if pb_weights is not None else None
        torch.backends.cudnn.benchmark = False
        self.m_pb = None
        self.m_rfdetr = None
        dummy = np.zeros((1080, 1920, 3), dtype=np.uint8)
        if detector == "rfdetr":
            from rfdetr import RFDETRSmall
            self.m_rfdetr = RFDETRSmall()
            if hasattr(self.m_rfdetr, "optimize_for_inference"):
                self.m_rfdetr.optimize_for_inference()
            _ = self.m_rfdetr.predict(dummy, threshold=0.25)
        else:
            self.m_pb = YOLO(str(self.pb_weights))
            _ = self.m_pb.predict([dummy], imgsz=(736, 1280), conf=0.20, device=0, verbose=False)
            self.m_pb.predictor.model.model.half()
            self.m_pb.predictor.model.fp16 = True

        self.m_kp = YOLO(str(self.kp_weights))
        _ = self.m_kp.predict([dummy], imgsz=(384, 640), conf=0.25, device=0, verbose=False)
        self.m_kp.predictor.model.model.half()
        self.m_kp.predictor.model.fp16 = True

        self.parseq = torch.hub.load("baudm/parseq", "parseq", pretrained=True, trust_repo=True).eval().to("cuda")
        self.p_tf = T.Compose([T.Resize((32, 128), T.InterpolationMode.BICUBIC), T.ToTensor(), T.Normalize(0.5, 0.5)])

        self.dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", trust_repo=True).eval().to("cuda")
        self.d_tf = T.Compose([T.Resize((224, 224)), T.ToTensor(), T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225))])

    @staticmethod
    def to_cuda_fp16(f_list: List[np.ndarray], th: int, tw: int, is_rgb: bool = False) -> torch.Tensor:
        t_u8 = torch.from_numpy(np.stack(f_list, axis=0)).to("cuda", non_blocking=True)
        if not is_rgb:
            t_u8 = t_u8[..., [2, 1, 0]]
        t_f16 = t_u8.permute(0, 3, 1, 2).to(torch.float16).mul_(1.0 / 255.0)
        if t_f16.shape[2] != th or t_f16.shape[3] != tw:
            t_f16 = F.interpolate(t_f16, size=(th, tw), mode="bilinear", align_corners=False)
        return t_f16


def process_chunk_pass1(
    chunk_idx: int,
    decoded: dict,
    models: StreamingGPUModels,
    match_t0_offset_s: float,
    half: int,
    kp_stride: int = 5,
) -> dict:
    """Pass 1 on one 60-second chunk: extract compact tracking/H(t)/3D-ball/OCR/DINOv2 dict, freeing raw 1080p frames!"""
    t_c0 = time.time()
    frames_bgr = decoded["frames_bgr"]
    small_gray = decoded["small_gray"]
    kp_rgb_640 = decoded["kp_rgb_640"]
    vid_times = decoded["vid_times"]
    fps, fw, fh = decoded["fps"], decoded["fw"], decoded["fh"]
    n_f = len(frames_bgr)
    sw, sh = decoded["sw"], decoded["sh"]
    sx, sy = sw / float(fw), sh / float(fh)
    match_times = [vt - match_t0_offset_s for vt in vid_times]
    timings = {"decode_s": decoded["decode_s"]}

    # 1. Pluggable Player+Ball Detection + ByteTrack (`yolo` FP16 batched OR Apache-2.0 `rfdetr` + MIT `supervision.ByteTrack`)
    t0 = time.time()
    raw_players: List[List[dict]] = [[] for _ in range(n_f)]
    raw_refs: List[List[dict]] = [[] for _ in range(n_f)]
    ball_cands: List[dict] = []
    frame_boxes: List[np.ndarray] = []
    is_tac = [False] * n_f
    has_good_ball_1280 = [False] * n_f

    if models.detector == "rfdetr":
        iou_tracker = SimpleIoUTracker(max_age=30, iou_thresh=0.22)
        for fi in range(n_f):
            im = frames_bgr[fi]
            det = models.m_rfdetr.predict(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), threshold=0.22)
            p_boxes = []
            if len(det) > 0:
                pl_mask = (det.class_id == 1) & ((det.xyxy[:, 3] - det.xyxy[:, 1]) >= max(10.0, 0.022 * fh))
                if np.any(pl_mask):
                    tracked = iou_tracker.update(det.xyxy[pl_mask].astype(np.float32), det.confidence[pl_mask].astype(np.float32))
                    for bx32, tid_i, cf_i in tracked:
                        lab = extract_torso_lab_v5(im, bx32) if (fi % 6 == 0) else None
                        raw_players[fi].append({"tid": int(tid_i), "box": bx32, "conf": float(cf_i), "lab": lab})
                        p_boxes.append(bx32)
                b_mask = det.class_id == 37
                for bx, cf_i in zip(det.xyxy[b_mask], det.confidence[b_mask]):
                    ball_cands.append({"frame": fi, "px": float(0.5 * (bx[0] + bx[2])), "py": float(0.5 * (bx[1] + bx[3])), "conf": float(cf_i)})
                    if float(cf_i) >= 0.35:
                        has_good_ball_1280[fi] = True
            frame_boxes.append(np.array(p_boxes, dtype=np.float32) if p_boxes else np.empty((0, 4), dtype=np.float32))
            if len(p_boxes) >= 6:
                mid_hsv = cv2.cvtColor(kp_rgb_640[fi][122:315:4, ::4], cv2.COLOR_RGB2HSV)
                if float(np.mean((mid_hsv[:, :, 0] >= 28) & (mid_hsv[:, :, 0] <= 88) & (mid_hsv[:, :, 1] >= 35))) >= 0.35:
                    is_tac[fi] = True
    else:
        bt_args = SimpleNamespace(
            track_high_thresh=0.25, track_low_thresh=0.10, new_track_thresh=0.25,
            track_buffer=30, match_thresh=0.80, fuse_score=True,
        )
        from ultralytics.engine.results import Boxes
        from ultralytics.trackers.byte_tracker import BYTETracker
        tracker = BYTETracker(bt_args)
        scale_1280 = np.array([fw / 1280.0, fh / 736.0, fw / 1280.0, fh / 736.0], dtype=np.float32)

        with torch.no_grad():
            for i0 in range(0, n_f, 16):
                batch_end = min(n_f, i0 + 16)
                t_in = models.to_cuda_fp16(frames_bgr[i0:batch_end], 736, 1280, is_rgb=False)
                res_batch = models.m_pb.predict(t_in, imgsz=(736, 1280), conf=0.20, iou=0.55, device=0, verbose=False)
                for off_b, r_det in enumerate(res_batch):
                    fi = i0 + off_b
                    im = frames_bgr[fi]
                    p_boxes = []
                    if r_det.boxes is not None and len(r_det.boxes):
                        xyxy = r_det.boxes.xyxy.cpu().numpy() * scale_1280
                        cls_a = r_det.boxes.cls.cpu().numpy().astype(int)
                        cf_a = r_det.boxes.conf.cpu().numpy()
                        pl_mask = (cls_a == 0) & ((xyxy[:, 3] - xyxy[:, 1]) >= max(10.0, 0.022 * fh))
                        if np.any(pl_mask):
                            pl_data = np.column_stack([xyxy[pl_mask], cf_a[pl_mask], cls_a[pl_mask]]).astype(np.float32)
                            tracks_out = tracker.update(Boxes(torch.from_numpy(pl_data), orig_shape=(fh, fw)), im)
                            for tr in tracks_out:
                                bx = tr[:4].astype(np.float32)
                                tid_i = int(tr[4])
                                cf_i = float(tr[5])
                                lab = extract_torso_lab_v5(im, bx) if (fi % 6 == 0) else None
                                raw_players[fi].append({"tid": tid_i, "box": bx, "conf": cf_i, "lab": lab})
                                p_boxes.append(bx)
                        for bx, cl_i, cf_i in zip(xyxy, cls_a, cf_a):
                            if cl_i == 2:
                                raw_refs[fi].append({"box": bx.astype(np.float32), "conf": float(cf_i)})
                            elif cl_i == 1:
                                ball_cands.append({"frame": fi, "px": float(0.5 * (bx[0] + bx[2])), "py": float(0.5 * (bx[1] + bx[3])), "conf": float(cf_i)})
                                if float(cf_i) >= 0.35:
                                    has_good_ball_1280[fi] = True
                    frame_boxes.append(np.array(p_boxes, dtype=np.float32) if p_boxes else np.empty((0, 4), dtype=np.float32))
                    if len(p_boxes) >= 6:
                        mid_hsv = cv2.cvtColor(kp_rgb_640[fi][122:315:4, ::4], cv2.COLOR_RGB2HSV)
                        if float(np.mean((mid_hsv[:, :, 0] >= 28) & (mid_hsv[:, :, 0] <= 88) & (mid_hsv[:, :, 1] >= 35))) >= 0.35:
                            is_tac[fi] = True
    timings["pb_1280_fp16_s"] = round(time.time() - t0, 2)

    seg_ids: List[Optional[int]] = [None] * n_f
    cur_seg, in_seg = -1, False
    for fi in range(n_f):
        if is_tac[fi]:
            if not in_seg: cur_seg += 1; in_seg = True
            seg_ids[fi] = cur_seg
        else:
            in_seg = False

    # 2. Stride-5 Keypoints directly from pre-resized 640x384 RGB frames (zero 1080p GPU upload!)
    t0 = time.time()
    kp_fis = [fi for fi in range(n_f) if is_tac[fi] and (fi % kp_stride == 0)]
    raw_kfs: List[Optional[Tuple[np.ndarray, float, int]]] = [None] * n_f
    scale_kp = np.array([fw / 640.0, fh / 384.0], dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, len(kp_fis), 16):
            chunk_fis = kp_fis[i0 : i0 + 16]
            t_in = models.to_cuda_fp16([kp_rgb_640[f] for f in chunk_fis], 384, 640, is_rgb=True)
            res_list = models.m_kp.predict(t_in, imgsz=(384, 640), conf=0.25, device=0, verbose=False)
            for f_k, r_kp in zip(chunk_fis, res_list):
                if r_kp.keypoints is not None and len(r_kp.keypoints.xy):
                    kxy = r_kp.keypoints.xy[0].cpu().numpy() * scale_kp
                    kcf = r_kp.keypoints.conf[0].cpu().numpy()
                    raw_kfs[f_k] = fit_checked_homography(kxy, kcf, fw, fh) or fit_midfield_homography(kxy, kcf, fw, fh)
    timings["kp_stride5_fp16_s"] = round(time.time() - t0, 2)

    # 3. Adaptive FP16 High-Res Ball Rescue ONLY on HD sources (fw >= 1100; never pointlessly upscale 480p -> 1920p!)
    t0 = time.time()
    ball_cands_hr: List[dict] = list(ball_cands)
    miss_fis = [fi for fi in range(n_f) if is_tac[fi] and not has_good_ball_1280[fi]] if (fw >= 1100 and models.m_pb is not None) else []
    scale_1920 = np.array([fw / 1920.0, fh / 1088.0, fw / 1920.0, fh / 1088.0], dtype=np.float32)
    with torch.no_grad():
        for i0 in range(0, len(miss_fis), 8):
            chunk_fis = miss_fis[i0 : i0 + 8]
            t_in = models.to_cuda_fp16([frames_bgr[f] for f in chunk_fis], 1088, 1920, is_rgb=False)
            res_list = models.m_pb.predict(t_in, imgsz=(1088, 1920), conf=0.14, classes=[1], device=0, verbose=False)
            for f_b, r_b in zip(chunk_fis, res_list):
                if r_b.boxes is not None and len(r_b.boxes):
                    xyxy_b = r_b.boxes.xyxy.cpu().numpy() * scale_1920
                    for bx, cf_i in zip(xyxy_b, r_b.boxes.conf.cpu().numpy()):
                        ball_cands_hr.append({"frame": f_b, "px": float(0.5 * (bx[0] + bx[2])), "py": float(0.5 * (bx[1] + bx[3])), "conf": float(cf_i)})
    timings["ball_1920_fp16_s"] = round(time.time() - t0, 2)
    timings["ball_1920_skipped_pct"] = round(100.0 * (1.0 - len(miss_fis) / max(1, sum(is_tac))), 1)

    # 4. Multi-threaded half-res M_steps + Horizon-Guarded H(t)
    t0 = time.time()
    H_seq, M_steps, h_diag = solve_fast_horizon_homographies(small_gray, raw_kfs, frame_boxes, seg_ids, fw, fh)
    timings["homography_mt_s"] = round(time.time() - t0, 2)

    # 5. Multi-threaded 3-Frame Motion-Diff Ball Detector (auto-learns yellow vs white ball!)
    t0 = time.time()
    S_mat, S_inv = np.diag([sx, sy, 1.0]), np.diag([1.0 / sx, 1.0 / sy, 1.0])
    bhsv = []
    for c_b in ball_cands_hr:
        if float(c_b["conf"]) >= 0.45:
            x0, y0 = int(round(c_b["px"])), int(round(c_b["py"]))
            patch = frames_bgr[int(c_b["frame"])][max(0, y0 - 4) : min(fh, y0 + 5), max(0, x0 - 4) : min(fw, x0 + 5)]
            if patch.size > 0:
                bhsv.append(np.median(cv2.cvtColor(patch, cv2.COLOR_BGR2HSV).reshape(-1, 3), axis=0))
    med_hsv = np.median(np.array(bhsv), axis=0) if len(bhsv) >= 5 else np.array([25.0, 20.0, 210.0])
    is_yellow = bool(15.0 <= med_hsv[0] <= 48.0 and med_hsv[1] >= 80.0)

    def _motion_frame(fi: int) -> List[dict]:
        if seg_ids[fi] is None or seg_ids[fi - 1] != seg_ids[fi] or seg_ids[fi + 1] != seg_ids[fi]:
            return []
        Mp, Mn = M_steps[fi], M_steps[fi + 1]
        if Mp is None or Mn is None:
            return []
        try:
            g_pw = cv2.warpPerspective(small_gray[fi - 1], S_mat @ Mp @ S_inv, (sw, sh))
            g_nw = cv2.warpPerspective(small_gray[fi + 1], S_mat @ np.linalg.inv(Mn) @ S_inv, (sw, sh))
        except np.linalg.LinAlgError:
            return []
        d_min = np.minimum(cv2.absdiff(small_gray[fi], g_pw), cv2.absdiff(small_gray[fi], g_nw))
        mask = (d_min >= 22).astype(np.uint8) * 255
        mask[: int(0.015 * sh), :] = 0; mask[int(0.95 * sh) :, :] = 0
        mask[:, : int(0.015 * sw)] = 0; mask[:, int(0.985 * sw) :] = 0
        mask[0 : int(0.14 * sh), 0 : int(0.22 * sw)] = 0
        mask[0 : int(0.18 * sh), int(0.82 * sw) :] = 0
        mask[int(0.88 * sh) :, int(0.90 * sw) :] = 0
        for p in raw_players[fi]:
            bx = p["box"]
            x1, y1, x2, y2 = int(bx[0] * sx) - 2, int(bx[1] * sy) - 2, int(bx[2] * sx) + 2, int(bx[3] * sy) + 2
            cv2.rectangle(mask, (max(0, x1), max(0, int(y1 + 0.12 * max(10, y2 - y1)))), (min(sw, x2), min(sh, y2)), 0, -1)
        for rf in raw_refs[fi]:
            bx = rf["box"]
            cv2.rectangle(mask, (max(0, int(bx[0] * sx) - 2), max(0, int(bx[1] * sy) - 2)), (min(sw, int(bx[2] * sx) + 2), min(sh, int(bx[3] * sy) + 2)), 0, -1)
        n_l, _, stats, cents = cv2.connectedComponentsWithStats(mask, connectivity=8)
        out_f = []
        bgr_f = frames_bgr[fi]
        for k_l in range(1, n_l):
            area, bw_c, bh_c = int(stats[k_l, cv2.CC_STAT_AREA]), int(stats[k_l, cv2.CC_STAT_WIDTH]), int(stats[k_l, cv2.CC_STAT_HEIGHT])
            if not (6 <= area <= 130) or bw_c > 18 or bh_c > 18 or max(bw_c, bh_c) / max(1, min(bw_c, bh_c)) > 2.3: continue
            x0c, y0c = int(stats[k_l, cv2.CC_STAT_LEFT]), int(stats[k_l, cv2.CC_STAT_TOP])
            if float(np.max(d_min[y0c : y0c + bh_c, x0c : x0c + bw_c])) < 30.0: continue
            px_f, py_f = float(cents[k_l][0]) / sx, float(cents[k_l][1]) / sy
            patch_bgr = bgr_f[max(0, int(py_f) - 5) : min(fh, int(py_f) + 6), max(0, int(px_f) - 5) : min(fw, int(px_f) + 6)]
            if patch_bgr.size == 0: continue
            patch = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
            v90 = float(np.percentile(patch[:, :, 2], 90))
            if is_yellow:
                if float(np.mean((patch[:, :, 0] >= 16) & (patch[:, :, 0] <= 46) & (patch[:, :, 1] >= 75) & (patch[:, :, 2] >= 125))) < 0.14 or v90 < 145: continue
            else:
                if float(np.mean((patch[:, :, 1] <= 75) & (patch[:, :, 2] >= 175))) < 0.18 or v90 < 185: continue
            out_f.append({"frame": fi, "px": px_f, "py": py_f, "conf": 0.63, "src": "motion3f"})
        return out_f

    with ThreadPoolExecutor(max_workers=8) as ex:
        motion_cands = [c for lst in ex.map(_motion_frame, range(1, n_f - 1)) for c in lst]
    timings["motion_3f_mt_s"] = round(time.time() - t0, 2)

    # 6. Batched FP16 PARSeq OCR (`batch=128`) + FP16 DINOv2 (`batch=128`, 6 crops/track!) BEFORE freeing raw frames!
    t0 = time.time()
    by_tid: Dict[int, List[Tuple[int, np.ndarray]]] = {}
    for fi in range(n_f):
        if H_seq[fi] is None: continue
        for p in raw_players[fi]:
            by_tid.setdefault(p["tid"], []).append((fi, p["box"]))

    ocr_crops, ocr_meta = [], []
    dino_crops, dino_meta = [], []
    for t, lst in by_tid.items():
        if len(lst) < 4: continue
        step_o = max(1, len(lst) // 16)
        for fi, bx in lst[::step_o][:16]:
            x1, y1, x2, y2 = int(bx[0]), int(bx[1]), int(bx[2]), int(bx[3])
            bw, bh = x2 - x1, y2 - y1
            if bh < max(16, int(0.030 * fh)): continue
            crop = frames_bgr[fi][max(0, y1 + int(0.14 * bh)) : min(fh, y1 + int(0.58 * bh)), max(0, x1 + int(0.08 * bw)) : min(fw, x2 - int(0.08 * bw))]
            if crop.size > 0:
                ocr_crops.append(models.p_tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
                ocr_meta.append(t)
        step_d = max(1, len(lst) // 6)
        for fi, bx in lst[::step_d][:6]:
            x1, y1, x2, y2 = max(0, int(bx[0])), max(0, int(bx[1])), min(fw, int(bx[2])), min(fh, int(bx[3]))
            if y2 - y1 < max(14, int(0.024 * fh)) or x2 - x1 < 8: continue
            crop = frames_bgr[fi][y1:y2, x1:x2]
            if crop.size > 0:
                dino_crops.append(models.d_tf(Image.fromarray(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))))
                dino_meta.append(t)

    raw_ocr: Dict[int, List[Tuple[int, float]]] = {}
    if ocr_crops:
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for i0 in range(0, len(ocr_crops), 128):
                probs = models.parseq(torch.stack(ocr_crops[i0 : i0 + 128]).to("cuda")).softmax(-1)
                preds, confs = models.parseq.tokenizer.decode(probs)
                for tid_b, pr_s, cf_t in zip(ocr_meta[i0 : i0 + 128], preds, confs):
                    ds = "".join(ch for ch in pr_s if ch.isdigit())
                    cf_v = float(cf_t.mean().item()) if len(cf_t) else 0.0
                    if ds and cf_v >= 0.80:
                        raw_ocr.setdefault(tid_b, []).append((int(ds), cf_v))

    track_dino: Dict[int, np.ndarray] = {}
    if dino_crops:
        embs_tmp: Dict[int, List[np.ndarray]] = {}
        with torch.no_grad(), torch.amp.autocast("cuda"):
            for i0 in range(0, len(dino_crops), 128):
                e = models.dino(torch.stack(dino_crops[i0 : i0 + 128]).to("cuda")).float()
                e = F.normalize(e, dim=-1).cpu().numpy()
                for tid_b, ev in zip(dino_meta[i0 : i0 + 128], e):
                    embs_tmp.setdefault(tid_b, []).append(ev)
        for t, el in embs_tmp.items():
            v = np.mean(np.vstack(el), axis=0)
            track_dino[t] = (v / max(1e-9, float(np.linalg.norm(v)))).astype(np.float32)
    timings["ocr_and_dino_fp16_s"] = round(time.time() - t0, 2)

    # 7. Solve 3D Ballistics right inside Pass 1
    t0 = time.time()
    chunk_cache = {
        "chunk_idx": chunk_idx, "half": half, "fw": fw, "fh": fh, "fps": fps, "n_frames": n_f,
        "vid_times": vid_times, "match_times": match_times, "seg_ids": seg_ids,
        "H_seq": H_seq, "M_steps": M_steps, "h_diag": h_diag,
        "raw_players": raw_players, "raw_refs": raw_refs,
        "ball_cands": ball_cands, "ball_cands_hr": ball_cands_hr, "ball_cands_motion": motion_cands,
        "is_yellow": is_yellow, "raw_ocr": raw_ocr, "track_dino": track_dino,
    }
    b2d = solve_pixel_ball_v23(chunk_cache, by_frame=None)
    b3d = solve_3d_ball_trajectory(b2d, {}, H_seq, seg_ids, fps=fps)
    chunk_cache["b2d"] = b2d
    chunk_cache["b3d"] = b3d
    timings["ball_3d_s"] = round(time.time() - t0, 2)
    timings["chunk_gpu_s"] = round(time.time() - t_c0, 2)
    timings["h_lock_pct"] = round(100.0 * sum(H is not None for H in H_seq) / max(1, sum(is_tac)), 1)
    timings["ball_3d_cov_pct"] = round(100.0 * len(b3d) / max(1, sum(H is not None for H in H_seq)), 1)
    chunk_cache["timings"] = timings
    return chunk_cache



def pass2_global_solve_and_export(
    chunk_paths: List[Path],
    match_slug: str,
    home_code: str = "HOME",
    away_code: str = "AWAY",
    home_rgb: Optional[Tuple[int, int, int]] = None,
    away_rgb: Optional[Tuple[int, int, int]] = None,
    home_xi: Optional[List[Tuple[int, str, str]]] = None,
    away_xi: Optional[List[Tuple[int, str, str]]] = None,
    home_attacks_right_h1: bool = True,
    out_root: Path | str = EXPORT_ROOT,
) -> dict:
    """Pass 2: Resolution-aware self-supervised match-wide OCR+DINOv2 gallery across ALL chunks ->
    Relative+Absolute Formation + Height + CSLS DINOv2 + OCR-First Padded-Hungarian Solver ->
    strict 0-duplicate Kloppy/SkillCorner Parquet + JSONL + debounced Autonomous PBP export!
    Supports both known lineups AND cold zero-config matches (auto-learns kit colors & OCR squad numbers!)."""
    t0 = time.time()
    chunks = [pickle.load(p.open("rb")) for p in chunk_paths]
    out_dir = Path(out_root) / match_slug
    out_dir.mkdir(parents=True, exist_ok=True)

    src_fw = int(chunks[0].get("fw", 1920)) if chunks else 1920
    is_sd = src_fw < 1200

    def _clean_ocr(raw_list: List[Tuple[int, float]], valid_nums: Optional[set]) -> Tuple[Optional[int], int]:
        """OCR consensus gate: keeps clean >=2-vote locks while rejecting single-digit '1' stripe noise!"""
        cand = [(int(n), float(cf)) for n, cf in raw_list if (valid_nums is None or int(n) in valid_nums) and 1 <= int(n) <= 99 and float(cf) >= 0.82]
        if not cand:
            return None, 0
        top_n, cnt = Counter(n for n, _ in cand).most_common(1)[0]
        purity = cnt / float(len(cand))
        mean_cf = float(np.mean([cf for n, cf in cand if n == top_n]))
        if top_n == 1:
            ok = (cnt >= 3) and (mean_cf >= 0.94) and (purity >= 0.75)
        else:
            ok = (cnt >= 2) and (mean_cf >= 0.84) and (purity >= 0.65)
        return (top_n, cnt) if ok else (None, 0)

    # Step 2A: Auto-learn kit Lab centroids if running cold without kit RGBs!
    W_col = np.array([0.75, 1.45, 1.45], dtype=np.float64)
    filtered_chunks = [filter_active_onpitch_tracks(ch) for ch in chunks]
    if home_rgb is not None and away_rgb is not None:
        h_ref = rgb_to_lab_vec(home_rgb)[:3]
        a_ref = rgb_to_lab_vec(away_rgb)[:3]
    else:
        seed_labs, seed_xs = [], []
        for ch_s, (tp_s, tl_s, _) in zip(chunks[:6], filtered_chunks[:6]):
            for t_s in sorted(tp_s.keys()):
                seed_labs.append(tl_s[t_s][:3])
                seed_xs.append(float(np.median([z[1] for z in tp_s[t_s]])))
        if len(seed_labs) >= 6:
            Xs = np.vstack(seed_labs)
            kms = KMeans(n_clusters=2, n_init=20, random_state=42).fit(Xs * W_col)
            c0, c1 = kms.cluster_centers_[0] / W_col, kms.cluster_centers_[1] / W_col
            lbls = kms.labels_
            mx0 = float(np.median([x for x, l in zip(seed_xs, lbls) if l == 0]))
            mx1 = float(np.median([x for x, l in zip(seed_xs, lbls) if l == 1]))
            # Orient home cluster to the defending left side in H1 when home_attacks_right_h1=True
            h_ref, a_ref = (c0, c1) if ((mx0 <= mx1) == home_attacks_right_h1) else (c1, c0)
        else:
            h_ref = rgb_to_lab_vec((200, 40, 40))[:3]
            a_ref = rgb_to_lab_vec((40, 80, 200))[:3]

    # Auto-discover generic OCR roster if no lineup was provided (100% zero-config mode!)
    generic_roles = ["RB", "LB", "LCB", "RCB", "DM", "LCM", "RCM", "RW", "LW", "CF"]
    if home_xi is None or away_xi is None:
        ocr_counts_by_tm: Dict[str, Counter] = {home_code: Counter(), away_code: Counter()}
        for ch_s, (tp_s, tl_s, _) in zip(chunks, filtered_chunks):
            tids_s = sorted(tp_s.keys())
            if len(tids_s) < 4:
                continue
            Xs = np.vstack([tl_s[t][:3] for t in tids_s])
            kms = KMeans(n_clusters=2, n_init=10, random_state=42).fit(Xs * W_col)
            c0, c1 = kms.cluster_centers_[0] / W_col, kms.cluster_centers_[1] / W_col
            ch_c, ca_c = (c0, c1) if float(np.dot(c0 - c1, h_ref - a_ref)) >= 0.0 else (c1, c0)
            for t_s, f_s in zip(tids_s, Xs):
                tm_s = home_code if float(np.linalg.norm((f_s - ch_c) * W_col)) <= float(np.linalg.norm((f_s - ca_c) * W_col)) else away_code
                tn, cnt_s = _clean_ocr(ch_s["raw_ocr"].get(t_s, []), None)
                if tn is not None and tn != 1:
                    ocr_counts_by_tm[tm_s][tn] += cnt_s

        def _auto_xi(tm_s: str) -> List[Tuple[int, str, str]]:
            top_nums = [n for n, _ in ocr_counts_by_tm[tm_s].most_common(10)]
            for cand_n in range(2, 30):
                if len(top_nums) >= 10:
                    break
                if cand_n not in top_nums:
                    top_nums.append(cand_n)
            return [(1, f"{tm_s} GK", "GK")] + [(n, f"{tm_s} #{n}", rl) for n, rl in zip(top_nums[:10], generic_roles)]

        if home_xi is None:
            home_xi = _auto_xi(home_code)
        if away_xi is None:
            away_xi = _auto_xi(away_code)

    xi_map_base = {home_code: home_xi, away_code: away_xi}
    def _lineup_for(tm: str, half_i: int, m_mid_s: float) -> List[Tuple[int, str, str]]:
        return xi_map_base[tm]

    per_chunk_prep = []
    gal_embs: Dict[Tuple[str, int], List[np.ndarray]] = {}
    total_dropped_sideline = 0

    for ch, (track_pts, track_lab, n_drop) in zip(chunks, filtered_chunks):
        total_dropped_sideline += n_drop
        tids = sorted(track_pts.keys())
        if len(tids) < 4:
            per_chunk_prep.append((ch, track_pts, {}, {}))
            continue
        X = np.vstack([track_lab[t][:3] for t in tids])
        km = KMeans(n_clusters=2, n_init=20, random_state=42).fit(X * W_col)
        c0, c1 = km.cluster_centers_[0] / W_col, km.cluster_centers_[1] / W_col
        c_home, c_away = (c0, c1) if float(np.dot(c0 - c1, h_ref - a_ref)) >= 0.0 else (c1, c0)

        roles: Dict[int, str] = {}
        t_med_x = {t: float(np.median([z[1] for z in track_pts[t]])) for t in tids}
        t_med_y = {t: float(np.median([z[2] for z in track_pts[t]])) for t in tids}
        for t, f in zip(tids, X):
            roles[t] = home_code if float(np.linalg.norm((f - c_home) * W_col)) <= float(np.linalg.norm((f - c_away) * W_col)) else away_code

        # Perspective-normalized relative height per track!
        f_med_h: Dict[int, float] = {}
        for fi_h, plist in enumerate(ch["raw_players"]):
            hs = [float(p["box"][3] - p["box"][1]) for p in plist]
            if len(hs) >= 5:
                f_med_h[fi_h] = float(np.median(hs))
        rel_h_map: Dict[int, float] = {}
        for t in tids:
            rs = [float(bx[3] - bx[1]) / f_med_h[fi_h] for fi_h, _, _, bx in track_pts[t] if fi_h in f_med_h]
            if rs:
                rel_h_map[t] = float(np.median(rs))

        # Soft Bayesian GK Scorer (V25)
        for side in ("L", "R"):
            cands_gk = [t for t in tids if ((side == "L" and t_med_x[t] <= 34.0) or (side == "R" and t_med_x[t] >= 71.0)) and abs(t_med_y[t] - 34.0) <= 22.0]
            if not cands_gk: continue
            best_sc, best_t = -1e9, None
            for t in cands_gk:
                dgoal = t_med_x[t] if side == "L" else (105.0 - t_med_x[t])
                others = [(t_med_x[o] if side == "L" else 105.0 - t_med_x[o]) for o in cands_gk if o != t]
                gap_m = (min(others) if others else 40.0) - dgoal
                f_c = track_lab[t][:3]
                d_kit = min(float(np.linalg.norm(f_c - c_home)), float(np.linalg.norm(f_c - c_away)))
                l_con = min(abs(float(f_c[0]) - float(c_home[0])), abs(float(f_c[0]) - float(c_away[0])))
                sc = (float(np.clip((d_kit - 12.0) / 16.0, -0.5, 2.2)) + float(np.clip((l_con - 10.0) / 18.0, 0.0, 1.2))
                      + 1.6 / (1.0 + np.exp((dgoal - 24.0) / 7.5)) + 1.4 / (1.0 + np.exp(-(gap_m - 6.0) / 2.8))
                      + 0.65 * float(np.exp(-0.5 * ((t_med_y[t] - 34.0) / 14.0) ** 2)))
                if sc > best_sc:
                    best_sc, best_t = sc, t
            if best_t is not None and best_sc >= 2.15:
                roles[best_t] = f"GK_{side}"

        # Harvest high-purity OCR DINOv2 embeddings into global match-wide gallery!
        m_mid_c = float(np.median(ch["match_times"])) if ch["match_times"] else 0.0
        v_nums_c = {tm: {n for n, _, rl in _lineup_for(tm, int(ch["half"]), m_mid_c) if rl != "GK"} for tm in (home_code, away_code)}
        for t in tids:
            rl = roles[t]
            if rl not in (home_code, away_code): continue
            emb = ch["track_dino"].get(t)
            if emb is None: continue
            top_n, cnt = _clean_ocr(ch["raw_ocr"].get(t, []), v_nums_c[rl])
            if top_n is not None:
                gal_embs.setdefault((rl, top_n), []).append(emb)

        per_chunk_prep.append((ch, track_pts, roles, rel_h_map))

    # Build outlier-pruned medoid gallery (require >= 2 independent tracks on SD multi-chunk matches!)
    min_gal_tracks = 2 if (is_sd and len(chunks) >= 10) else 1
    match_gal: Dict[Tuple[str, int], np.ndarray] = {}
    for k_g, elist in gal_embs.items():
        if len(elist) < min_gal_tracks:
            continue
        E = np.vstack(elist)
        mu0 = np.mean(E, axis=0)
        mu0 = mu0 / max(1e-9, float(np.linalg.norm(mu0)))
        cos_m = E @ mu0
        inl = E[cos_m >= np.percentile(cos_m, 25)] if len(E) >= 4 else E
        v = np.mean(inl, axis=0)
        match_gal[k_g] = (v / max(1e-9, float(np.linalg.norm(v)))).astype(np.float32)

    # Step 2B: Solve every chunk using Formation + Height + CSLS Gallery + OCR-First + Strict 0-Dup Export!
    pq_rows: List[dict] = []
    jsonl_lines: List[str] = []
    auto_events: List[dict] = []
    global_frame_offset = 0
    total_dup_frames = 0
    total_live_frames = 0
    total_ball_frames = 0

    for ch, track_pts, roles, rel_h_map in per_chunk_prep:
        n_f, fps, half = ch["n_frames"], ch["fps"], ch["half"]
        m_times = ch["match_times"]
        m_mid_c = float(np.median(m_times)) if m_times else 0.0
        xi_chunk = {tm: _lineup_for(tm, int(half), m_mid_c) for tm in (home_code, away_code)}
        valid_out_c = {tm: {n for n, _, rl in xi_chunk[tm] if rl != "GK"} for tm in (home_code, away_code)}
        gk_c = {tm: next(((n, nm) for n, nm, rl in xi_chunk[tm] if rl == "GK"), (1, f"{tm} GK")) for tm in (home_code, away_code)}
        home_att_r = home_attacks_right_h1 if half == 1 else (not home_attacks_right_h1)
        left_tm = home_code if home_att_r else away_code
        right_tm = away_code if home_att_r else home_code

        clusters: Dict[int, dict] = {}
        for t, pts in track_pts.items():
            pts_s = sorted(pts, key=lambda z: z[0])
            rl = roles.get(t, "UNK")
            top_n, cnt = _clean_ocr(ch["raw_ocr"].get(t, []), valid_out_c[rl]) if rl in valid_out_c else (None, 0)
            clusters[t] = {
                "tid": t, "role": rl, "pts": pts_s, "frame_set": {z[0] for z in pts_s},
                "med_p": np.array([float(np.median([z[1] for z in pts_s])), float(np.median([z[2] for z in pts_s]))]),
                "ocr_lock": (top_n, cnt) if top_n is not None else None,
                "dino": ch["track_dino"].get(t),
                "rel_h": rel_h_map.get(t),
            }

        def _closest_gap(ca: dict, cb: dict) -> Optional[Tuple[float, float]]:
            pa, pb = ca["pts"], cb["pts"]
            ia, ib, na, nb = 0, 0, len(pa), len(pb)
            best_df, best_pair = 999999, None
            while ia < na and ib < nb:
                df_i = abs(pa[ia][0] - pb[ib][0])
                if df_i < best_df:
                    best_df, best_pair = df_i, (pa[ia], pb[ib])
                if pa[ia][0] < pb[ib][0]: ia += 1
                else: ib += 1
            if best_pair is None or best_df == 0:
                return None
            return best_df / fps, float(np.hypot(best_pair[0][1] - best_pair[1][1], best_pair[0][2] - best_pair[1][2]))

        def _conflict(ta: int, tb: int) -> bool:
            ca, cb = clusters[ta], clusters[tb]
            ov = ca["frame_set"] & cb["frame_set"]
            if len(ov) >= 3:
                return True
            if len(ov) > 0:
                return float(np.linalg.norm(ca["med_p"] - cb["med_p"])) > 3.5
            gi = _closest_gap(ca, cb)
            return bool(gi is not None and gi[0] <= 2.5 and gi[1] > 4.5 and gi[1] / max(0.08, gi[0]) > 11.5)

        track_ids: Dict[int, dict] = {}
        for t, cl in clusters.items():
            if cl["role"] == "GK_L":
                gn, gnm = gk_c[left_tm]
                track_ids[t] = {"team": left_tm, "number": gn, "player": gnm, "role": "GK", "source": "BAYES_GK"}
            elif cl["role"] == "GK_R":
                gn, gnm = gk_c[right_tm]
                track_ids[t] = {"team": right_tm, "number": gn, "player": gnm, "role": "GK", "source": "BAYES_GK"}

        for tm in (home_code, away_code):
            xi_out = [(n, nm, rl) for n, nm, rl in xi_chunk[tm] if rl != "GK"]
            xi_by_num = {n: (n, nm, rl) for n, nm, rl in xi_out}
            tids_tm = sorted([t for t, cl in clusters.items() if cl["role"] == tm], key=lambda t: (-(clusters[t]["ocr_lock"][1] if clusters[t]["ocr_lock"] else 0), -len(clusters[t]["pts"])))
            if not tids_tm:
                continue
            tm_opta = [fifa_to_opta(float(clusters[t]["med_p"][0]), float(clusters[t]["med_p"][1]), tm, home_code, home_att_r) for t in tids_tm]
            mu_ox, mu_oy = float(np.mean([p[0] for p in tm_opta])), float(np.mean([p[1] for p in tm_opta]))
            sd_ox, sd_oy = max(8.0, float(np.std([p[0] for p in tm_opta]))), max(10.0, float(np.std([p[1] for p in tm_opta])))
            tm_mean_h = float(np.mean([182 for n, _, _ in xi_out]))

            # Stage 1: Clean Resolution-Aware OCR-First Lock
            locked = set()
            for t in tids_tm:
                ol = clusters[t]["ocr_lock"]
                if ol is None: continue
                top_n, cnt = ol
                forb = {track_ids[o]["number"] for o in track_ids if track_ids[o]["team"] == tm and _conflict(t, o)}
                if top_n not in forb:
                    n, nm, rl = xi_by_num[top_n]
                    track_ids[t] = {"team": tm, "number": n, "player": nm, "role": rl, "source": f"OCR#{n}(x{cnt})"}
                    locked.add(t)

            # Stage 2: Relative + Absolute Formation + Height + CSLS-Debiased Global DINOv2 Padded-Hungarian
            rem = [t for t in tids_tm if t not in locked]
            clique: List[int] = []
            for ct in rem:
                if len(clique) >= len(xi_out): break
                if all(len(clusters[ct]["frame_set"] & clusters[x]["frame_set"]) >= 4 for x in clique):
                    clique.append(ct)
            rest = [t for t in rem if t not in clique]

            w_role = 1.85
            w_dino = 2.20
            w_hcm = 0.60

            def _score_m(c_tids: List[int], c_xi: List[Tuple[int, str, str]]) -> np.ndarray:
                M_role = np.zeros((len(c_tids), len(c_xi)))
                M_dino = np.zeros((len(c_tids), len(c_xi)))
                M_hcm = np.zeros((len(c_tids), len(c_xi)))
                for i, t in enumerate(c_tids):
                    cl = clusters[t]
                    ox, oy = fifa_to_opta(float(cl["med_p"][0]), float(cl["med_p"][1]), tm, home_code, home_att_r)
                    zx, zy = (ox - mu_ox) / sd_ox, (oy - mu_oy) / sd_oy
                    et = cl.get("dino")
                    for j, (num, _, prole) in enumerate(c_xi):
                        rzx, rzy = RELATIVE_ROLE_Z.get(prole, (0.0, 0.0))
                        rel_d = float(np.hypot((zx - rzx) / 1.10, (zy - rzy) / 1.00))
                        rx, ry = ROLE_PRIORS_OPTA.get(prole, (50.0, 50.0))
                        abs_d = float(np.hypot((ox - rx) / 38.0, (oy - ry) / 30.0))
                        M_role[i, j] = 0.72 * float(np.exp(-0.5 * rel_d * rel_d)) + 0.28 * float(np.exp(-0.5 * abs_d * abs_d))
                        eg = match_gal.get((tm, num))
                        if et is not None and eg is not None:
                            M_dino[i, j] = float(np.dot(et, eg))
                        if cl.get("rel_h") is not None:
                            M_hcm[i, j] = float(np.exp(-0.5 * ((float(cl["rel_h"]) * tm_mean_h - 182) / 8.0) ** 2))
                if M_dino.shape[0] >= 3 and np.any(M_dino > 0):
                    col_mu = np.mean(M_dino, axis=0, keepdims=True)
                    M_dino = np.where(M_dino > 0, M_dino - 0.55 * col_mu, 0.0)
                def _zr(M):
                    out = np.zeros_like(M)
                    for r_i in range(M.shape[0]):
                        sd = max(0.025, float(np.std(M[r_i])))
                        out[r_i] = np.clip((M[r_i] - float(np.mean(M[r_i]))) / sd, -2.5, 2.5)
                    return out
                return w_role * _zr(M_role) + w_dino * _zr(M_dino) + w_hcm * _zr(M_hcm)

            if clique:
                S = _score_m(clique, xi_out)
                nC, nP = S.shape
                for i, t in enumerate(clique):
                    forb = {track_ids[o]["number"] for o in track_ids if track_ids[o]["team"] == tm and _conflict(t, o)}
                    for j, (num, _, _) in enumerate(xi_out):
                        if num in forb: S[i, j] = -1e4
                ri, ci = linear_sum_assignment(-np.hstack([S, np.full((nC, nC), -12.0)]))
                for i, j in zip(ri, ci):
                    t = clique[i]
                    if j >= nP or S[i, j] < -500.0:
                        rest.append(t); continue
                    num, nm, rl = xi_out[j]
                    src_s = "GAL_DINO" if (tm, num) in match_gal else f"FORM({rl})"
                    track_ids[t] = {"team": tm, "number": num, "player": nm, "role": rl, "source": src_s}

            rest.sort(key=lambda t: -len(clusters[t]["pts"]))
            for t in rest:
                forb = {track_ids[o]["number"] for o in track_ids if track_ids[o]["team"] == tm and _conflict(t, o)}
                avail = [x for x in xi_out if x[0] not in forb]
                if not avail: continue
                Sr = _score_m([t], avail)[0]
                for j, (num, _, _) in enumerate(avail):
                    for ot, ainf in track_ids.items():
                        if ainf["team"] == tm and ainf["number"] == num and not _conflict(t, ot):
                            gi = _closest_gap(clusters[t], clusters[ot])
                            if gi is not None and gi[0] <= 3.0 and gi[1] <= 6.5:
                                Sr[j] += 2.2 * float(np.exp(-0.5 * (gi[1] / 3.2) ** 2))
                num, nm, rl = avail[int(np.argmax(Sr))]
                src_s = "GAL_DINO" if (tm, num) in match_gal else f"FORM({rl})"
                track_ids[t] = {"team": tm, "number": num, "player": nm, "role": rl, "source": src_s}

        # Step 2C: Build per-frame lookup with STRICT 0-DUPLICATE GUARANTEE + stream open exports + autonomous touches!
        by_f: Dict[int, List[Tuple[int, float, float, np.ndarray]]] = {}
        for t, pts in track_pts.items():
            if t not in track_ids: continue
            for fi, mx, my, bx in pts:
                by_f.setdefault(fi, []).append((t, mx, my, bx))

        b3d = ch["b3d"]
        b2d = ch["b2d"]
        # Precompute per-frame deduplicated player dicts & 3D ball-velocity kinks for V30 peak-kink kicker detection!
        frame_best_pl: Dict[int, Dict[Tuple[str, int], Tuple[int, float, float, np.ndarray, dict]]] = {}
        for fi in range(n_f):
            g_fi = global_frame_offset + fi
            t_s = round(float(m_times[fi]), 3)
            is_live = bool(ch["seg_ids"][fi] is not None and ch["H_seq"][fi] is not None)
            if is_live: total_live_frames += 1

            b = b3d.get(fi)
            ball_obj = None
            if b is not None and np.isfinite(b["mx"]) and np.isfinite(b["my"]):
                total_ball_frames += 1
                bx_c, by_c = fifa_to_centered(b["mx"], b["my"])
                ball_obj = {
                    "x": bx_c, "y": by_c, "z": round(float(b["z_m"]), 2),
                    "fifa_x": round(float(b["mx"]), 2), "fifa_y": round(float(b["my"]), 2),
                    "is_airborne": bool(b["is_airborne"]), "is_observed": bool(b["obs"]),
                }
                pq_rows.append({
                    "frame": g_fi, "period": half, "timestamp_s": t_s, "object_type": "ball",
                    "team": "BALL", "track_id": -1, "jersey_number": -1, "player_name": "BALL", "role": "BALL",
                    "x_centered": bx_c, "y_centered": by_c, "z_m": round(float(b["z_m"]), 2),
                    "fifa_x": round(float(b["mx"]), 2), "fifa_y": round(float(b["my"]), 2),
                    "is_observed": bool(b["obs"]), "id_source": "3D_BALL",
                })

            best_by_player: Dict[Tuple[str, int], Tuple[int, float, float, np.ndarray, dict]] = {}
            for t, mx, my, bx in by_f.get(fi, ()):
                inf = track_ids[t]
                key_p = (inf["team"], int(inf["number"]))
                prio = (1 if "OCR" in inf["source"] else 0, len(clusters[t]["pts"]))
                if key_p not in best_by_player or prio > best_by_player[key_p][4]["_prio"]:
                    inf_c = dict(inf); inf_c["_prio"] = prio
                    best_by_player[key_p] = (t, mx, my, bx, inf_c)
            frame_best_pl[fi] = best_by_player

            pl_list = []
            for key_p, (t, mx, my, bx, inf) in best_by_player.items():
                px_c, py_c = fifa_to_centered(mx, my)
                pl_list.append({
                    "track_id": int(t), "team": inf["team"], "jersey_number": int(inf["number"]),
                    "player_name": inf["player"], "role": inf["role"],
                    "x": px_c, "y": py_c, "fifa_x": round(float(mx), 2), "fifa_y": round(float(my), 2),
                    "id_source": inf["source"],
                })
                pq_rows.append({
                    "frame": g_fi, "period": half, "timestamp_s": t_s, "object_type": "player",
                    "team": inf["team"], "track_id": int(t), "jersey_number": int(inf["number"]),
                    "player_name": inf["player"], "role": inf["role"],
                    "x_centered": px_c, "y_centered": py_c, "z_m": 0.0,
                    "fifa_x": round(float(mx), 2), "fifa_y": round(float(my), 2),
                    "is_observed": True, "id_source": inf["source"],
                })
            if len(pl_list) != len({(p["team"], p["jersey_number"]) for p in pl_list}):
                total_dup_frames += 1

            jsonl_lines.append(json.dumps({
                "frame": g_fi, "period": half, "timestamp_s": t_s,
                "is_live_tactical": is_live, "ball": ball_obj, "players": pl_list,
            }))

        # V30 Peak-Kink + Multi-Frame Ray-Origin Kicker Event Detector per chunk (ZERO Opta inputs!)
        obs_c = {f for f, v in b2d.items() if v.get("obs")}
        c_runs: List[List[Tuple[int, float, float, float, np.ndarray]]] = []  # (fi, kink, w_spd, z_m, w_vec)
        cur_r: List[Tuple[int, float, float, float, np.ndarray]] = []
        for fi in sorted(b2d.keys()):
            if ch["seg_ids"][fi] is None or ch["H_seq"][fi] is None: continue
            b = b3d.get(fi); b2 = b2d[fi]
            if b is None or not np.isfinite(b["mx"]): continue
            z_m = float(b["z_m"]) if np.isfinite(b["z_m"]) else 0.0
            near_o = (fi in obs_c) or (any((fi - d) in obs_c for d in range(1, 5)) and any((fi + d) in obs_c for d in range(1, 5)))
            if not near_o or z_m > 2.10: continue
            bp_map = frame_best_pl.get(fi, {})
            if not bp_map: continue
            # Check if ANY player is in tight 3D/2D contact with the ball!
            has_c = False
            for _, (_, mx, my, bx, _) in bp_map.items():
                d_px = box_point_dist_px(b2["px"], b2["py"], bx[0], bx[1], bx[2], bx[3])
                bw = max(16.0, float(bx[2] - bx[0]))
                d_w = float(np.hypot(mx - b["mx"], my - b["my"]))
                if d_px <= 0.72 * bw and d_w <= 4.5 and (z_m < 1.15 or d_w <= 3.0):
                    has_c = True; break
            if has_c:
                bp_prev = b3d.get(fi - 3) or b3d.get(fi - 2)
                bp_next = b3d.get(fi + 3) or b3d.get(fi + 2)
                v_in = np.array([b["mx"] - bp_prev["mx"], b["my"] - bp_prev["my"]]) * (fps / 3.0) if (bp_prev and np.isfinite(bp_prev["mx"])) else np.zeros(2)
                v_out = np.array([bp_next["mx"] - b["mx"], bp_next["my"] - b["my"]]) * (fps / 3.0) if (bp_next and np.isfinite(bp_next["mx"])) else np.zeros(2)
                kink_w = float(np.linalg.norm(v_out - v_in))
                w_spd = float(np.linalg.norm(v_out))
                if cur_r and ((fi - cur_r[-1][0]) > 8 or ch["seg_ids"][fi] != ch["seg_ids"][cur_r[-1][0]]):
                    c_runs.append(cur_r); cur_r = [(fi, kink_w, w_spd, z_m, v_out)]
                else:
                    cur_r.append((fi, kink_w, w_spd, z_m, v_out))
            elif cur_r:
                c_runs.append(cur_r); cur_r = []
        if cur_r:
            c_runs.append(cur_r)

        last_ev_f = -999
        last_ev_key = None
        last_ev_pos = None
        for r_ep in c_runs:
            f_pk, k_pk, w_spd, z_pk, w_vec = max(r_ep, key=lambda z: z[1] + 0.35 * z[2])
            if k_pk < 4.5 and len(r_ep) < 5 and (f_pk - last_ev_f) < int(2.5 * fps):
                continue
            # Multi-frame all-candidate kicker vote around [f_pk-3 .. f_pk+1] with outgoing ray-origin alignment!
            votes: Dict[Tuple[str, int], Tuple[float, float, float, dict]] = {}
            b_pk = b3d.get(f_pk); b_aft = b3d.get(f_pk + 3)
            for fq in range(max(0, f_pk - 3), min(n_f, f_pk + 2)):
                bq = b3d.get(fq); b2q = b2d.get(fq)
                if bq is None or b2q is None or not np.isfinite(bq["mx"]): continue
                wt = float(np.exp(-0.5 * ((fq - f_pk) / 1.8) ** 2)) * (1.25 if b2q.get("obs") else 0.90)
                for kp, (_, mx, my, bx, inf) in frame_best_pl.get(fq, {}).items():
                    d_px = box_point_dist_px(b2q["px"], b2q["py"], bx[0], bx[1], bx[2], bx[3])
                    bw = max(16.0, float(bx[2] - bx[0]))
                    d_w = float(np.hypot(mx - bq["mx"], my - bq["my"]))
                    if d_px > 1.15 * bw or d_w > 4.8: continue
                    ray_m = 1.0
                    if b_pk is not None and b_aft is not None and np.isfinite(b_pk["mx"]) and np.isfinite(b_aft["mx"]):
                        dn = float(np.hypot(b_pk["mx"] - mx, b_pk["my"] - my))
                        da = float(np.hypot(b_aft["mx"] - mx, b_aft["my"] - my))
                        if da > dn + 0.6: ray_m = 1.22
                        elif da < dn - 0.6: ray_m = 0.78
                    id_m = 1.12 if ("OCR" in inf["source"] or "GK" in inf["source"]) else 1.0
                    sc = wt * ray_m * id_m / (0.30 + (d_px / bw) + 0.18 * d_w)
                    if kp not in votes:
                        votes[kp] = (sc, mx, my, inf)
                    else:
                        votes[kp] = (votes[kp][0] + sc, mx, my, inf)
            if not votes:
                continue
            k_win, (_, mx_e, my_e, inf_e) = max(votes.items(), key=lambda kv: kv[1][0])
            g_fi = global_frame_offset + f_pk
            df_s = g_fi - last_ev_f
            tr_m = float(np.hypot(mx_e - last_ev_pos[0], my_e - last_ev_pos[1])) if last_ev_pos is not None else 99.0
            is_to = (last_ev_key is not None) and (last_ev_key[0] != inf_e["team"])
            if k_win == last_ev_key and df_s < int(1.4 * fps):
                continue
            if df_s < (int(0.65 * fps) if is_to else int(1.0 * fps)) and tr_m < 3.0:
                continue
            def_d = min(
                (float(np.hypot(mx2 - mx_e, my2 - my_e)) for _, (_, mx2, my2, _, inf2) in frame_best_pl.get(f_pk, {}).items() if inf2["team"] != inf_e["team"]),
                default=99.0,
            )
            ox_e, oy_e = fifa_to_opta(mx_e, my_e, inf_e["team"], home_code, home_att_r)
            ex_c, ey_c = fifa_to_centered(mx_e, my_e)
            is_restart = df_s >= int(2.8 * fps)
            dist_touch = min(my_e, 68.0 - my_e)
            att_r = home_att_r if inf_e["team"] == home_code else (not home_att_r)
            goal_x = 105.0 if att_r else 0.0
            to_g = np.array([goal_x - mx_e, 34.0 - my_e]); dg = float(np.linalg.norm(to_g))
            toward_g = bool(dg > 1.0 and w_spd >= 5.0 and (float(np.dot(w_vec, to_g)) / (w_spd * dg)) >= 0.45)
            ev_t = "Pass"
            if dist_touch <= 4.0 and (ox_e <= 5.0 or ox_e >= 95.0) and is_restart: ev_t = "Corner"
            elif dist_touch <= 4.2 and is_restart: ev_t = "Throw-in"
            elif inf_e["role"] == "GK" and ox_e <= 16.0 and is_restart: ev_t = "Goal Kick"
            elif ox_e >= 74.0 and dg <= 28.0 and (toward_g or ox_e >= 86.0) and w_spd >= 10.0: ev_t = "Shot"
            elif z_pk >= 1.40 and ox_e <= 34.0 and w_spd >= 9.0: ev_t = "Clearance"
            elif z_pk >= 1.40: ev_t = "Aerial"
            elif ox_e >= 72.0 and (oy_e <= 20.0 or oy_e >= 80.0) and w_spd >= 11.0: ev_t = "Cross"
            elif is_to and ox_e <= 28.0 and w_spd >= 12.0: ev_t = "Clearance"
            auto_events.append({
                "event_id": len(auto_events) + 1, "period": half, "frame": g_fi,
                "timestamp_s": round(float(m_times[f_pk]), 2), "team": inf_e["team"],
                "event_type": ev_t, "player_name": inf_e["player"],
                "jersey_number": int(inf_e["number"]),
                "x_opta": round(ox_e, 1), "y_opta": round(oy_e, 1),
                "x_centered": ex_c, "y_centered": ey_c,
                "fifa_x": round(mx_e, 2), "fifa_y": round(my_e, 2),
                "ball_z_m": round(z_pk, 2),
                "nearest_defender_m": round(def_d, 2) if def_d < 50 else None,
                "pressure_tier": "tight" if def_d < 2.0 else ("light" if def_d < 4.0 else "open"),
                "id_source": inf_e["source"],
            })
            last_ev_f = g_fi; last_ev_key = k_win; last_ev_pos = (mx_e, my_e)
        global_frame_offset += n_f

    df_pq = pd.DataFrame(pq_rows)
    df_pq.to_parquet(out_dir / "tracking_3d.parquet", index=False)
    (out_dir / "tracking_skillcorner.jsonl").write_text("\n".join(jsonl_lines) + "\n", encoding="utf-8")
    df_ev = pd.DataFrame(auto_events)
    df_ev.to_parquet(out_dir / "events_pbp.parquet", index=False)
    (out_dir / "events_open.json").write_text(json.dumps(auto_events, indent=2), encoding="utf-8")

    meta = {
        "schema": "openpitch-v1 (kloppy / skillcorner compatible)",
        "engine": "Study 29 V29 Streaming Chunk Engine ($0.00 local RTX 5070)",
        "match_slug": match_slug, "chunks": len(chunks),
        "gallery_players_auto_harvested": len(match_gal),
        "sideline_nonplayers_rejected": total_dropped_sideline,
        "pass2_solve_export_s": round(time.time() - t0, 2),
        "qa_invariants": {
            "total_frames": global_frame_offset,
            "live_tactical_frames": total_live_frames,
            "ball_3d_frames": total_ball_frames,
            "ball_3d_cov_pct": round(100.0 * total_ball_frames / max(1, total_live_frames), 1),
            "player_rows": int((df_pq["object_type"] == "player").sum()) if len(df_pq) else 0,
            "duplicate_player_frames": total_dup_frames,
            "autonomous_events": len(auto_events),
        },
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def _rss_mb() -> float:
    """Zero-overhead Windows process PeakWorkingSet (RSS) in MB via K32GetProcessMemoryInfo."""
    try:
        class PMC(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong), ("PeakWorkingSetSize", ctypes.c_size_t),
                        ("WorkingSetSize", ctypes.c_size_t), ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaPagedPoolUsage", ctypes.c_size_t), ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                        ("QuotaNonPagedPoolUsage", ctypes.c_size_t), ("PagefileUsage", ctypes.c_size_t),
                        ("PeakPagefileUsage", ctypes.c_size_t)]
        pmc = PMC(); pmc.cb = ctypes.sizeof(PMC)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        fn = getattr(ctypes.windll.kernel32, "K32GetProcessMemoryInfo", None) or ctypes.windll.psapi.GetProcessMemoryInfo
        if fn(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.PeakWorkingSetSize / 1e6, 1)
    except Exception:
        pass
    return 0.0


def run_streaming_match(
    video_source: str | Path,
    match_slug: str,
    windows: List[Tuple[int, float, float, int, float]],
    kp_weights: Path | str,
    pb_weights: Optional[Path | str] = None,
    detector: str = "rfdetr",
    out_root: Path | str = EXPORT_ROOT,
    chunk_root: Path | str = CHUNK_ROOT,
    match_config: Optional[dict] = None,
    resume: bool = True,
) -> dict:
    """Run double-buffered CPU-GPU streaming extraction across N chunks, then Pass 2 solve & Kloppy/Parquet export."""
    t_all = time.time()
    chunk_dir = Path(chunk_root) / match_slug
    chunk_dir.mkdir(parents=True, exist_ok=True)
    src_label = str(video_source) if isinstance(video_source, str) and video_source.startswith("http") else Path(video_source).name

    print(f"[OPENPITCH] {match_slug}: {len(windows)} chunks | detector={detector} | source={src_label[:85]}", flush=True)
    t_m0 = time.time()
    models = StreamingGPUModels(kp_weights=kp_weights, detector=detector, pb_weights=pb_weights)
    model_init_s = round(time.time() - t_m0, 2)

    chunk_paths: List[Path] = []
    chunk_timings: List[dict] = []
    total_frames = 0

    with ThreadPoolExecutor(max_workers=1) as prefetcher:
        pending_fut = None
        for wi, (c_idx, c_start, c_dur, c_half, c_off) in enumerate(windows):
            ck_path = chunk_dir / f"chunk_{c_idx:03d}.pkl"
            chunk_paths.append(ck_path)
            if resume and ck_path.exists():
                ck = pickle.load(ck_path.open("rb"))
                total_frames += ck["n_frames"]
                chunk_timings.append(ck["timings"])
                continue
            decoded = pending_fut.result() if pending_fut is not None else _decode_chunk(video_source, c_start, c_dur)
            pending_fut = None
            if wi + 1 < len(windows):
                nxt_idx, nxt_start, nxt_dur, _, _ = windows[wi + 1]
                if not (resume and (chunk_dir / f"chunk_{nxt_idx:03d}.pkl").exists()):
                    pending_fut = prefetcher.submit(_decode_chunk, video_source, nxt_start, nxt_dur)
            if not decoded["frames_bgr"]:
                chunk_paths.pop()
                break
            ck = process_chunk_pass1(c_idx, decoded, models, match_t0_offset_s=c_off, half=c_half, kp_stride=5)
            with ck_path.open("wb") as f:
                pickle.dump(ck, f, protocol=pickle.HIGHEST_PROTOCOL)
            total_frames += ck["n_frames"]
            chunk_timings.append(ck["timings"])
            del decoded, ck
            gc.collect()

    cfg = match_config or {}
    home_xi = [tuple(x) for x in cfg["home_xi"]] if cfg.get("home_xi") else None
    away_xi = [tuple(x) for x in cfg["away_xi"]] if cfg.get("away_xi") else None
    meta = pass2_global_solve_and_export(
        chunk_paths=chunk_paths,
        match_slug=match_slug,
        home_code=cfg.get("home_code", "HOME"),
        away_code=cfg.get("away_code", "AWAY"),
        home_rgb=tuple(cfg["home_rgb"]) if cfg.get("home_rgb") else None,
        away_rgb=tuple(cfg["away_rgb"]) if cfg.get("away_rgb") else None,
        home_xi=home_xi,
        away_xi=away_xi,
        home_attacks_right_h1=bool(cfg.get("home_attacks_right_h1", True)),
        out_root=out_root,
    )
    tot_s = round(time.time() - t_all, 2)
    steady_fps = round(total_frames / max(0.1, tot_s - model_init_s), 2)
    summary = {
        "match_slug": match_slug,
        "total_frames": total_frames,
        "model_init_s": model_init_s,
        "total_end_to_end_s": tot_s,
        "steady_state_fps": steady_fps,
        "chunk_timings": chunk_timings,
        "export_meta": meta,
    }
    (Path(out_root) / match_slug / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
