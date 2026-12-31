# OpenPitch — Local GPU Broadcast Video → 3D Tracking & Play-by-Play (`$0.00`) <img src="man/figures/logo.png" align="right" height="139" alt="openpitch hex logo" />

OpenPitch extracts **25 Hz 3D player + ball tracking** (`x, y, z_m`) and **autonomous zero-Opta play-by-play events** (including defensive pressure qualifiers `nearest_defender_m` and `pressure_tier`) directly from single-camera TV football broadcasts on a single consumer GPU — with **zero API costs**, **zero Opta/commercial inputs**, and **zero manual labels**.

Outputs are written in open community schemas compatible with **Kloppy** and **SkillCorner** (`tracking_3d.parquet`, `tracking_skillcorner.jsonl`, `events_pbp.parquet`, `events_open.json`, `metadata.json`), containing **strictly derived factual coordinates & events** (zero video or audio frames).

## Verified Benchmarks (`$0.00` Local RTX 5070, Zero Opta Inputs)

| Benchmark | Full 90-Min `480p` (`n = 1,078` Opta) | Full 90-Min `1080p` (`n = 1,078` Opta) | 6-Clip UHD `1080p` (`n = 43` Opta) |
|---|---:|---:|---:|
| Output Rows (`0` nulls / `0` dups) | `1,311,627` (`13.5 MB`) | **`1,415,434`** (`14.6 MB`) | `49,730` |
| 3D Ball Coverage / Airborne `>= 1.5 m` | `60.2%` / `2.2%` | **`73.1%` / `10.3%`** | `75–90%` |
| Gallery Harvested / Sideline Rejected | `27` / `72` | **`28` / `160`** | `29` / `0` |
| **Zero-Opta PBP:** Event F1 (Rec / Prec) | `61.4%` (`74.5%` / `52.2%`) | **`64.8%`** (`73.6%` / `57.9%`) | **`79.1%`** (`79.1%` / `79.1%`) |
| **Zero-Opta PBP:** Action Acc (Strict / Equiv) | — | **`75.2%` / `83.7%`** | `50.0%` / `55.9%` |
| **Tracking-ID Diagnostic:** Median Spatial Error | `2.88 m` | **`2.66 m`** (all 100 mins!) | `3.57–4.43 m` |
| **Tracking-ID Diagnostic:** Top-1 / Top-3 | `34.6%` / `60.1%` | **`48.7%` / `73.5%`** (`H1 48.6%`, `H2 48.8%`) | **`88.4%` / `100.0%`** (`13/13` M1) |

- **Cold Zero-Shot Unseen Match (`Man City vs Arsenal`, `07:54–08:16` Haaland Goal, Zero Gallery):** `90.5%` 3D white-ball coverage, `6/8 (75.0%)` Top-1, `8/8 (100.0%)` Top-3, shot location within `0.6 m` of Opta.
- **V31 TensorRT 11.5 FP16 Turbo Speed (RTX 5070):** **`417.7 fps`** detector (`5.76×` vs PyTorch FP16 with `99.98%` parity) → **`24.0 min` per full 90-min `1080p` match at Full `25 Hz` (`93.8 fps`)**, or **`17.3 min` at `12.5 Hz` + `25 Hz` interp (`129.8 fps`)**!

## Why OpenPitch?

- **100% Apache-2.0 / MIT default stack:** Uses **RF-DETR** (Apache-2.0) + **`SimpleIoUTracker`** (SciPy Hungarian, Apache-2.0/BSD) + **DINOv2** (Apache-2.0) + **PARSeq** (Apache-2.0) + **Kloppy** (MIT). Optional `--detector yolo` / `openpitch turbo` TensorRT plugin is supported locally if you supply custom weights.
- **Cold Zero-Config Ready:** Works even with **no lineup JSON and no kit RGBs** — auto-learns the two on-pitch team kit Lab centroids via K-Means and auto-discovers recurring OCR jersey numbers across the match.
- **True 3D Ballistics (`X, Y, Z`):** Separates airborne long balls from ground passes via ballistic parabola fitting (`z(t) = v_z t - 0.5 g t²`) and 3-frame camera-compensated motion differencing (auto-learns white vs yellow winter balls).
- **Zero-overfit broadcast robustness:**
  - Broadcast horizon geometry guard (`<= 8°` far-touchline slope) + half-res multi-threaded Lucas-Kanade `M_steps` homography tracking (`99.4%–100.0%` frame lock).
  - **Active In-Play Pitch Membership Gate:** Drops sideline stewards, linesmen, coaches, and warming-up substitutes while preserving goal-line defenders, goalkeepers inside the net, and touchline restarts.
  - **Two-Pass Self-Supervised Identity Solver + V30 Peak-Kink Autonomous PBP:** Harvests clean `>= 2`-vote jersey OCR tracks across the entire match into a DINOv2 gallery, solves every frame via CSLS column-debiased matching, Soft Bayesian GK scoring, and Padded-Hungarian zero-duplicate assignment (`0` duplicate players per frame), and detects typed touches/passes/crosses/shots/clearances/aerials/restarts purely from 3D ball-velocity kinks and ray-origin kicker alignment.

## Component Licenses

| Component | Default Role | License |
|---|---|---|
| `RF-DETR` (`RFDETRSmall`) | Player + ball detection (`61.1 fps`, `68.8%` raw white-ball cov) | **Apache-2.0** |
| `SimpleIoUTracker` (SciPy Hungarian) | Zero-dependency multi-object tracking | **Apache-2.0 / BSD** |
| `DINOv2` (`dinov2_vits14`) | Self-supervised appearance re-ID | **Apache-2.0** |
| `PARSeq` | Jersey number OCR | **Apache-2.0** |
| `OpenCV` + `PyAV` + `SciPy` | Homography, optical flow, 3D ballistics, Hungarian solver | **Apache-2.0 / BSD** |
| `Kloppy` | Standard football tracking/event data loader | **MIT** |
| *(Optional)* `ultralytics` + `tensorrt` (`openpitch turbo`) | Local FP16 TensorRT turbo engine (`94–130 fps` steady-state) | AGPL-3.0 / NVIDIA (opt-in) |

## Quickstart

```bash
pip install -e .

# 1. 100% Apache-2.0 / MIT mode (zero AGPL dependencies, cold zero-config):
openpitch run --video match.mp4 --slug my_match --kp-weights pitch_kp.pt --detector rfdetr --chunk-s 60

# 2. Optional YOLO FP16 detector mode:
pip install -e ".[yolo]"
openpitch run --video match.mp4 --slug my_match --kp-weights pitch_kp.pt --pb-weights player_ball.pt --detector yolo --sync-json sync.json

# 3. Validate and load output directly into Kloppy:
openpitch kloppy-check open_exports/my_match
python examples/load_with_kloppy.py open_exports/my_match
```

## Output Schema (`open_exports/<match_slug>/`)

- `tracking_3d.parquet`: Tidy 25 Hz table (`frame`, `period`, `timestamp_s`, `object_type`, `team`, `jersey_number`, `player_name`, `role`, `x_centered [-52.5..52.5]`, `y_centered [-34..34]`, `z_m`, `fifa_x [0..105]`, `fifa_y [0..68]`, `is_observed`, `id_source`).
- `tracking_skillcorner.jsonl`: Frame-by-frame SkillCorner-compatible JSON lines (`ball` with 3D `z`, deduplicated `players` array).
- `events_pbp.parquet` & `events_open.json`: Zero-Opta autonomous play-by-play (`Pass`, `Shot`, `Cross`, `Clearance`, `Aerial`, `Throw-in`, `Corner`, `Goal Kick`) with `x_opta`, `y_opta`, `ball_z_m`, `nearest_defender_m`, and `pressure_tier` (`tight < 2m`, `light < 4m`, `open >= 4m`).
- `metadata.json`: Pitch dimensions, schema version, and self-verified QA invariants (`duplicate_player_frames == 0`, `h_lock_pct`, `ball_3d_cov_pct`).
