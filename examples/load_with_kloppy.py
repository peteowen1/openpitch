"""Example: Load any OpenPitch export directory into a native Kloppy TrackingDataset + pandas DataFrame."""
from __future__ import annotations

import sys
from pathlib import Path

from openpitch.kloppy_io import load_openpitch_as_kloppy


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python examples/load_with_kloppy.py <path/to/open_exports/match_slug>")
        raise SystemExit(1)
    export_dir = Path(sys.argv[1])
    ds = load_openpitch_as_kloppy(export_dir)
    df = ds.to_df(engine="pandas")
    print(f"Loaded Kloppy TrackingDataset: frames={len(ds.frames)} | teams={[t.name for t in ds.metadata.teams]} | shape={df.shape}")


if __name__ == "__main__":
    main()
