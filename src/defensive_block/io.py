"""Load one SkillCorner open-data match into DataFrames."""
from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

BALL_ID = -1
FPS = 10

TRACKING_COLUMNS = [
    "frame", "period", "player_id", "team_id", "x", "y", "z",
    "is_detected", "possession_group", "possession_player_id",
]


@dataclass
class Match:
    """One match.

    meta: match_id, pitch_length, pitch_width, home_team_id, away_team_id,
          home_team_side (direction per period), fps.
    players: one row per spell on the pitch: player_id, team_id, role, short_name, start_frame, end_frame (inclusive).
    tracking: long format, one row per frame and object. The ball is player_id == BALL_ID and carries
              z, possession_group and possession_player_id; player rows leave those empty. role is the player's
              role from the match file (fixed per player per match), empty for the ball.
    events, phases: the raw CSVs. Phases cover frame_start <= frame < frame_end.
    clock: game clock in seconds per frame (index frame), from the tracking timestamp; None when unknown.
    """

    match_id: int
    meta: dict
    players: pd.DataFrame
    tracking: pd.DataFrame
    events: pd.DataFrame
    phases: pd.DataFrame
    attrition: list = field(default_factory=list)
    clock: pd.Series | None = None


def match_dir(match_id: int | str, data_dir: str | Path = "data") -> Path:
    return Path(data_dir) / "matches" / str(match_id)


def list_matches(data_dir: str | Path = "data") -> list[int]:
    root = Path(data_dir) / "matches"
    return sorted(int(p.name) for p in root.iterdir() if p.is_dir() and p.name.isdigit())


def _players_table(raw: dict) -> pd.DataFrame:
    rows = []
    for p in raw["players"]:
        pt = p.get("playing_time") or {}
        spells = pt.get("sequences") or []
        if not spells and pt.get("total"):
            spells = [pt["total"]]
        for s in spells:
            if s.get("start_frame") is None:
                continue
            rows.append(
                dict(
                    player_id=int(p["id"]),
                    team_id=int(p["team_id"]),
                    role=p["player_role"]["acronym"],
                    short_name=p.get("short_name"),
                    start_frame=int(s["start_frame"]),
                    end_frame=int(s["end_frame"]),
                )
            )
    return pd.DataFrame(rows, columns=["player_id", "team_id", "role", "short_name", "start_frame", "end_frame"])


def parse_timestamp(ts) -> float:
    """'HH:MM:SS.ss' (SkillCorner tracking timestamp, game clock) to seconds; NaN when missing or malformed."""
    try:
        h, m, sec = str(ts).split(":")
        return int(h) * 3600 + int(m) * 60 + float(sec)
    except (ValueError, AttributeError):
        return float("nan")


def _read_tracking(path: Path, team_of: dict[int, int]) -> tuple[pd.DataFrame, dict, pd.Series]:
    rows = []
    clock = {}
    n_lines = n_no_period = 0
    with open(path, encoding="utf-8") as f:
        for line in f:
            n_lines += 1
            r = json.loads(line)
            period = r.get("period")
            if period is None:
                n_no_period += 1
                continue
            fr = r["frame"]
            clock[fr] = parse_timestamp(r.get("timestamp"))
            for p in r.get("player_data") or []:
                pid = p["player_id"]
                rows.append((fr, period, pid, team_of.get(pid), p["x"], p["y"], None, p["is_detected"], None, None))
            b = r.get("ball_data") or {}
            pos = r.get("possession") or {}
            rows.append(
                (fr, period, BALL_ID, None, b.get("x"), b.get("y"), b.get("z"),
                 b.get("is_detected"), pos.get("group"), pos.get("player_id"))
            )
    df = pd.DataFrame(rows, columns=TRACKING_COLUMNS)
    df["is_detected"] = df["is_detected"].fillna(False).astype(bool)
    for c in ("x", "y", "z", "team_id", "possession_player_id"):
        df[c] = pd.to_numeric(df[c], errors="coerce")
    df["possession_group"] = df["possession_group"].astype("category")
    info = dict(step="tracking_frames", before=n_lines, after=n_lines - n_no_period,
                reason="frames with no period (before kick-off / between halves)")
    return df, info, pd.Series(clock, name="clock_s", dtype=float).rename_axis("frame")


def load_match(match_id: int | str, data_dir: str | Path = "data") -> Match:
    d = match_dir(match_id, data_dir)
    mid = int(match_id)
    with open(d / f"{mid}_match.json", encoding="utf-8") as f:
        raw = json.load(f)
    players = _players_table(raw)
    team_of = {int(p["id"]): int(p["team_id"]) for p in raw["players"]}
    tracking, info, clock = _read_tracking(d / f"{mid}_tracking_extrapolated.jsonl", team_of)
    role_of = {int(p["id"]): p["player_role"]["acronym"] for p in raw["players"]}
    tracking["role"] = tracking["player_id"].map(role_of)
    log.info("%s: %s", mid, info)
    events = pd.read_csv(d / f"{mid}_dynamic_events.csv", low_memory=False)
    phases = pd.read_csv(d / f"{mid}_phases_of_play.csv")
    meta = dict(
        match_id=mid,
        pitch_length=float(raw["pitch_length"]),
        pitch_width=float(raw["pitch_width"]),
        home_team_id=int(raw["home_team"]["id"]),
        away_team_id=int(raw["away_team"]["id"]),
        home_team_name=raw["home_team"].get("short_name"),
        away_team_name=raw["away_team"].get("short_name"),
        home_team_side=list(raw["home_team_side"]),
        fps=FPS,
    )
    return Match(match_id=mid, meta=meta, players=players, tracking=tracking, events=events, phases=phases,
                 attrition=[info], clock=clock)
