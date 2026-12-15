"""Synthetic matches for unit tests. Nothing here reads data/."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from defensive_block.io import BALL_ID, Match

HOME, AWAY = 1, 2
PITCH_LENGTH = 105.0

# Home back four, defending the left goal (x = -52.5) in period 1.
LB, LCB, RCB, RB, DM = 11, 12, 13, 14, 15
BACK_FOUR_Y = {LB: 22.0, LCB: 7.0, RCB: -7.0, RB: -22.0}
BASE_DEPTH = 20.0


def depth_to_x(depth, direction="left_to_right", pitch_length=PITCH_LENGTH):
    depth = np.asarray(depth, dtype=float)
    half = pitch_length / 2
    return depth - half if direction == "left_to_right" else half - depth


def default_players(n_frames: int) -> list[dict]:
    roles = {LB: "LB", LCB: "LCB", RCB: "RCB", RB: "RB", DM: "DM"}
    rows = [dict(player_id=p, team_id=HOME, role=r, start_frame=0, end_frame=n_frames - 1) for p, r in roles.items()]
    rows.append(dict(player_id=21, team_id=AWAY, role="CF", start_frame=0, end_frame=n_frames - 1))
    return rows


def build_match(
    n_frames: int = 100,
    players: list[dict] | None = None,
    depth: dict | None = None,
    y: dict | None = None,
    detected: dict | None = None,
    ball_x=-10.0,
    ball_y=0.0,
    events: pd.DataFrame | None = None,
    phase_type: str = "low_block",
    periods: np.ndarray | None = None,
    home_team_side=("left_to_right", "right_to_left"),
    pitch_length: float = PITCH_LENGTH,
) -> Match:
    """Build a Match where the home team defends.

    depth: player_id -> depth-from-own-goal array (or scalar); NaN means absent from tracking.
    Positions are converted to x using the home team's side in each frame's period.
    """
    frames = np.arange(n_frames)
    periods = np.ones(n_frames, dtype=int) if periods is None else np.asarray(periods)
    players = default_players(n_frames) if players is None else players
    depth = depth or {}
    y = y or {}
    detected = detected or {}
    side_by_period = {1: home_team_side[0], 2: home_team_side[1]}
    home_dir = np.array([side_by_period[p] for p in periods])

    rows = []
    for pl in players:
        pid = pl["player_id"]
        if pl["team_id"] == HOME:
            d = np.broadcast_to(np.asarray(depth.get(pid, BASE_DEPTH), dtype=float), (n_frames,))
            x = np.where(home_dir == "left_to_right", d - pitch_length / 2, pitch_length / 2 - d)
        else:
            x = np.full(n_frames, -15.0) if home_dir[0] == "left_to_right" else np.full(n_frames, 15.0)
        yy = np.broadcast_to(np.asarray(y.get(pid, BACK_FOUR_Y.get(pid, 0.0)), dtype=float), (n_frames,))
        det = np.broadcast_to(np.asarray(detected.get(pid, True), dtype=bool), (n_frames,))
        for f in frames:
            if np.isnan(x[f]):
                continue
            rows.append((f, periods[f], pid, x[f], yy[f], np.nan, bool(det[f]), None, np.nan))
    ball = np.broadcast_to(np.asarray(ball_x, dtype=float), (n_frames,))
    bally = np.broadcast_to(np.asarray(ball_y, dtype=float), (n_frames,))
    for f in frames:
        rows.append((f, periods[f], BALL_ID, ball[f], bally[f], 0.0, True, "away team", np.nan))
    tracking = pd.DataFrame(
        rows, columns=["frame", "period", "player_id", "x", "y", "z", "is_detected", "possession_group", "possession_player_id"]
    )
    team_of = {pl["player_id"]: pl["team_id"] for pl in players}
    tracking["team_id"] = tracking["player_id"].map(team_of)
    tracking["role"] = tracking["player_id"].map({pl["player_id"]: pl["role"] for pl in players})
    tracking = tracking.sort_values(["frame", "player_id"]).reset_index(drop=True)

    pl_df = pd.DataFrame(players)[["player_id", "team_id", "role", "start_frame", "end_frame"]]
    pl_df["short_name"] = pl_df["player_id"].astype(str)

    phases = pd.DataFrame(
        [
            dict(
                frame_start=0,
                frame_end=n_frames,  # half-open
                period=1,
                team_in_possession_id=AWAY,
                team_out_of_possession_phase_type=phase_type,
            )
        ]
    )
    meta = dict(
        match_id=999,
        pitch_length=pitch_length,
        pitch_width=68.0,
        home_team_id=HOME,
        away_team_id=AWAY,
        home_team_side=list(home_team_side),
        fps=10,
    )
    if events is None:
        events = make_events([])
    return Match(match_id=999, meta=meta, players=pl_df, tracking=tracking, events=events, phases=phases)


EVENT_COLUMNS = ["event_id", "frame_start", "frame_end", "event_type", "player_id", "team_id", "start_type",
                 "end_type", "force_backward", "last_line_break", "pass_outcome"]


def make_events(rows: list[dict]) -> pd.DataFrame:
    """Dynamic events with the columns the library reads; missing fields are empty (force_backward False)."""
    df = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    df["event_id"] = range(len(df))
    fb = df["force_backward"].astype(object)
    df["force_backward"] = fb.where(fb.notna(), False).astype(bool)
    for c in ("frame_start", "frame_end", "player_id", "team_id"):
        df[c] = pd.to_numeric(df[c])
    return df


def ramp(n_frames: int, start: int, end: int, d0: float, d1: float) -> np.ndarray:
    """Depth that holds d0, moves linearly to d1 between frames start and end, then holds."""
    f = np.arange(n_frames)
    return np.interp(f, [start, end], [d0, d1])


@pytest.fixture
def make_match():
    return build_match
