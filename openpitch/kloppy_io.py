"""Native Kloppy 3.18+ TrackingDataset loader for OpenPitch open_exports directories."""
from __future__ import annotations

import json
from datetime import timedelta
from pathlib import Path

from kloppy.domain import (
    DatasetFlag,
    Frame,
    Ground,
    Metadata,
    Orientation,
    Period,
    Player,
    PlayerData,
    Point,
    Point3D,
    Provider,
    SkillCornerCoordinateSystem,
    Team,
    TrackingDataset,
)


def load_openpitch_as_kloppy(export_dir: Path | str) -> TrackingDataset:
    """Load an OpenPitch `open_exports/<slug>/` directory into a native Kloppy `TrackingDataset`."""
    export_dir = Path(export_dir)
    meta_raw = json.loads((export_dir / "metadata.json").read_text(encoding="utf-8"))
    jsonl_path = export_dir / "tracking_skillcorner.jsonl"
    raw_frames = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    teams_by_code: dict[str, Team] = {}
    players_by_key: dict[tuple[str, int], Player] = {}
    for fr in raw_frames:
        for p in fr.get("players", []):
            tc = str(p["team"])
            if tc not in teams_by_code:
                ground = Ground.HOME if len(teams_by_code) == 0 else Ground.AWAY
                teams_by_code[tc] = Team(team_id=tc, name=tc, ground=ground)
            key = (tc, int(p["jersey_number"]))
            if key not in players_by_key:
                pl = Player(
                    player_id=f"{tc}_{p['jersey_number']}",
                    team=teams_by_code[tc],
                    jersey_no=int(p["jersey_number"]),
                    name=str(p["player_name"]),
                )
                players_by_key[key] = pl
                teams_by_code[tc].players.append(pl)

    periods_by_id: dict[int, Period] = {}
    kloppy_frames: list[Frame] = []
    for fr in raw_frames:
        pid = int(fr["period"])
        if pid not in periods_by_id:
            periods_by_id[pid] = Period(id=pid, start_timestamp=timedelta(seconds=0), end_timestamp=timedelta(seconds=3600))
        b = fr.get("ball")
        ball_pt = Point3D(x=float(b["x"]), y=float(b["y"]), z=float(b["z"])) if b else None
        p_data = {}
        for p in fr.get("players", []):
            pl = players_by_key[(str(p["team"]), int(p["jersey_number"]))]
            p_data[pl] = PlayerData(coordinates=Point(x=float(p["x"]), y=float(p["y"])))
        kloppy_frames.append(
            Frame(
                frame_id=int(fr["frame"]),
                timestamp=timedelta(seconds=max(0.0, float(fr["timestamp_s"]))),
                period=periods_by_id[pid],
                statistics=[],
                ball_coordinates=ball_pt,
                ball_state=None,
                ball_owning_team=None,
                players_data=p_data,
                other_data={},
            )
        )

    cs = SkillCornerCoordinateSystem(pitch_length=105.0, pitch_width=68.0)
    meta = Metadata(
        teams=list(teams_by_code.values()),
        periods=list(periods_by_id.values()),
        pitch_dimensions=cs.pitch_dimensions,
        score=None,
        frame_rate=float(meta_raw.get("fps", 25.0)),
        orientation=Orientation.STATIC_HOME_AWAY,
        provider=Provider.OTHER,
        flags=DatasetFlag.BALL_STATE,
        coordinate_system=cs,
    )
    return TrackingDataset(records=kloppy_frames, metadata=meta)
