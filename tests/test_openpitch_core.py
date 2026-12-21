"""Self-contained unit & roundtrip tests for OpenPitch (zero external repo or video dependencies)."""
from __future__ import annotations

import json
import tempfile
from pathlib import Path

import numpy as np

from openpitch.ball3d import solve_3d_ball_trajectory
from openpitch.kloppy_io import load_openpitch_as_kloppy
from openpitch.pitch import PITCH_29_METERS, fifa_to_centered, fifa_to_opta, project_pts
from openpitch.tracking import SimpleIoUTracker, filter_active_onpitch_tracks


def test_pitch_geometry_and_coords() -> None:
    assert PITCH_29_METERS.shape == (29, 2)
    cx, cy = fifa_to_centered(52.5, 34.0)
    assert (cx, cy) == (0.0, 0.0)
    ox, oy = fifa_to_opta(105.0, 0.0, "HOME", "HOME", home_attacks_right=True)
    assert (ox, oy) == (100.0, 100.0)
    pts = project_pts(np.eye(3), np.array([[10.0, 20.0]]))
    assert np.allclose(pts, [[10.0, 20.0]])


def test_simple_iou_tracker_preserves_ids() -> None:
    tr = SimpleIoUTracker(iou_thr=0.25, max_age=5)
    b0 = np.array([[100, 100, 140, 200], [300, 150, 340, 250]], dtype=np.float32)
    r0 = tr.update(b0, np.array([0.9, 0.85], dtype=np.float32))
    ids0 = [t for _, t, _ in r0]
    b1 = b0 + np.array([5, 2, 5, 2], dtype=np.float32)
    r1 = tr.update(b1, np.array([0.92, 0.88], dtype=np.float32))
    ids1 = [t for _, t, _ in r1]
    assert ids0 == ids1 and len(set(ids0)) == 2


def test_active_pitch_gate_rejects_sideline_steward() -> None:
    # Identity homography: image pixel == FIFA meter
    H_seq = [np.eye(3, dtype=np.float64) for _ in range(10)]
    seg_ids = [0] * 10
    raw_players = []
    for _ in range(10):
        raw_players.append([
            {"tid": 1, "box": np.array([49.0, 25.0, 51.0, 34.0], dtype=np.float32), "lab": np.array([50, 160, 140, 160, 140], dtype=np.float32)},
            # Steward standing 2.4m behind the goal line at X=107.4, Y=10.0 (outside goal mouth!)
            {"tid": 99, "box": np.array([106.4, 5.0, 108.4, 10.0], dtype=np.float32), "lab": np.array([60, 128, 128, 128, 128], dtype=np.float32)},
        ])
    ch = {"H_seq": H_seq, "seg_ids": seg_ids, "raw_players": raw_players, "ball_cands": [], "ball_cands_hr": []}
    pts, labs, n_drop = filter_active_onpitch_tracks(ch)
    assert 1 in pts and 99 not in pts and n_drop == 1


def test_kloppy_roundtrip_export() -> None:
    with tempfile.TemporaryDirectory() as td:
        d = Path(td)
        (d / "metadata.json").write_text(json.dumps({"fps": 25.0, "qa_invariants": {"duplicate_player_frames": 0}}), encoding="utf-8")
        lines = []
        for f in range(15):
            lines.append(json.dumps({
                "frame": f, "period": 1, "timestamp_s": round(f / 25.0, 3),
                "ball": {"x": -10.0 + f * 0.5, "y": 2.0, "z": 0.4},
                "players": [
                    {"team": "HOME", "jersey_number": 8, "player_name": "HOME #8", "x": -10.0 + f * 0.2, "y": 2.0},
                    {"team": "AWAY", "jersey_number": 4, "player_name": "AWAY #4", "x": 12.0 - f * 0.1, "y": -3.0},
                ],
            }))
        (d / "tracking_skillcorner.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
        ds = load_openpitch_as_kloppy(d)
        df = ds.to_df(engine="pandas")
        assert len(ds.frames) == 15
        assert df.shape[0] == 15 and df.shape[1] >= 10


def test_3d_ball_solver_handles_empty() -> None:
    out = solve_3d_ball_trajectory({}, {}, [np.eye(3)] * 5, [0] * 5, fps=25.0)
    assert out == {}
