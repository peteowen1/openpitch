"""OpenPitch CLI — 100% Apache-2.0 / MIT single-camera broadcast football video -> 3D tracking & zero-Opta PBP."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from openpitch import __version__


def main() -> None:
    ap = argparse.ArgumentParser(
        prog="openpitch",
        description=f"OpenPitch v{__version__} — Broadcast football video -> 25 Hz 3D tracking & zero-Opta PBP (Kloppy compatible).",
    )
    sub = ap.add_subparsers(dest="command", required=True)

    p_run = sub.add_parser("run", help="Run 2-pass streaming extraction (Apache-2.0 RF-DETR default, optional --detector yolo)")
    p_run.add_argument("--video", type=str, required=True, help="Local video file path or HTTP/HTTPS stream URL")
    p_run.add_argument("--slug", type=str, required=True, help="Match identifier for outputs")
    p_run.add_argument("--out-dir", type=Path, default=Path("open_exports"), help="Root output directory")
    p_run.add_argument("--cache-dir", type=Path, default=Path(".openpitch_chunks"), help="Resumable per-chunk checkpoint dir")
    p_run.add_argument("--kp-weights", type=Path, required=True, help="Path to 29-keypoint pitch pose model weights (.pt)")
    p_run.add_argument("--pb-weights", type=Path, default=None, help="Optional player/ball YOLO weights (required only if --detector yolo)")
    p_run.add_argument("--detector", type=str, default="rfdetr", choices=["rfdetr", "yolo"])
    p_run.add_argument("--match-config", type=Path, default=None, help="Optional JSON with team codes/colors/lineups (omit for cold zero-config)")
    p_run.add_argument("--sync-json", type=Path, default=None, help="Optional two-half kickoff sync JSON (auto-skips halftime)")
    p_run.add_argument("--start-s", type=float, default=0.0)
    p_run.add_argument("--duration-s", type=float, default=60.0)
    p_run.add_argument("--chunk-s", type=float, default=60.0)
    p_run.add_argument("--match-t0", type=float, default=0.0)
    p_run.add_argument("--half", type=int, default=1)
    p_run.add_argument("--no-resume", action="store_true")

    p_kl = sub.add_parser("kloppy-check", help="Validate an OpenPitch export directory with Kloppy TrackingDataset")
    p_kl.add_argument("export_dir", type=Path, help="Path to open_exports/<match_slug>")

    args = ap.parse_args()
    if args.command == "kloppy-check":
        from openpitch.kloppy_io import load_openpitch_as_kloppy

        ds = load_openpitch_as_kloppy(args.export_dir)
        df = ds.to_df(engine="pandas")
        meta = json.loads((args.export_dir / "metadata.json").read_text(encoding="utf-8"))
        print(f"Kloppy OK: frames={len(ds.frames)} | teams={[t.name for t in ds.metadata.teams]} | df={df.shape} | qa={meta.get('qa_invariants')}")
        return

    if args.command == "run":
        from openpitch.engine import run_streaming_match

        mcfg = json.loads(args.match_config.read_text(encoding="utf-8")) if (args.match_config and args.match_config.exists()) else None
        windows = []
        if args.sync_json is not None and args.sync_json.exists():
            sy = json.loads(args.sync_json.read_text(encoding="utf-8"))
            c_idx = 0
            for h_i, m0, m1 in ((1, -3.0, 2840.0), (2, 2697.0, 5885.0)):
                if str(h_i) not in sy:
                    continue
                off_s = float(sy[str(h_i)]["offset_sec"])
                cur_v, end_v = off_s + m0, off_s + m1
                while cur_v < end_v - 1.0:
                    dur = min(args.chunk_s, end_v - cur_v)
                    windows.append((c_idx, cur_v, dur, h_i, off_s))
                    cur_v += dur
                    c_idx += 1
        else:
            cur, c_idx = args.start_s, 0
            while cur < args.start_s + args.duration_s - 0.5:
                dur = min(args.chunk_s, args.start_s + args.duration_s - cur)
                windows.append((c_idx, cur, dur, args.half, args.match_t0))
                cur += dur
                c_idx += 1

        run_streaming_match(
            video_source=args.video,
            match_slug=args.slug,
            windows=windows,
            kp_weights=args.kp_weights,
            pb_weights=args.pb_weights,
            detector=args.detector,
            out_root=args.out_dir,
            chunk_root=args.cache_dir,
            match_config=mcfg,
            resume=not args.no_resume,
        )


if __name__ == "__main__":
    main()
