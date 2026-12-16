"""A synthetic match for `python -m defensive_block demo`: the pipeline runs without downloading any data.

Thirty seconds of a low block. The home back four defends the left goal; two step-outs are planted:
  - the left centre-back steps 5 m out towards the ball at about 10:04 and the attackers shoot through his gap;
  - the right-back steps 6 m out at about 10:17 and wins the ball within 1.5 s (disrupted).
Nothing here is real data. Positions are in SkillCorner's centred metres (pitch 105 x 68).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .io import BALL_ID, FPS, Match

HOME, AWAY = 101, 202
N = 300  # 30 s at 10 fps
CLOCK_START_S = 600.0  # 10:00 on the match clock
PITCH_LENGTH, PITCH_WIDTH = 105.0, 68.0
BASE_DEPTH = 20.0  # back-line depth from own goal (m)

HOME_PLAYERS = {  # player_id: (role, short name, lateral y, depth from own goal)
    1: ("GK", "Keeper", 0.0, 3.0),
    2: ("LB", "Left-back", 22.0, BASE_DEPTH),
    3: ("LCB", "Left centre-back", 7.0, BASE_DEPTH),
    4: ("RCB", "Right centre-back", -7.0, BASE_DEPTH),
    5: ("RB", "Right-back", -22.0, BASE_DEPTH),
    6: ("LDM", "Left midfielder", 8.0, 32.0),
    7: ("RDM", "Right midfielder", -8.0, 32.0),
}
AWAY_PLAYERS = {21: ("CF", "Striker", 3.0, 26.0), 22: ("LW", "Winger", -24.0, 30.0), 23: ("AM", "Ten", 0.0, 38.0)}


def _depth_path(pid: int, f: np.ndarray) -> np.ndarray:
    d = HOME_PLAYERS[pid][3]
    if pid == 3:  # LCB: out from frame 30 to 45, back by 70
        return np.interp(f, [30, 45, 60, 70], [d, d + 5.0, d + 5.0, d])
    if pid == 5:  # RB: out from 160 to 175, back by 210
        return np.interp(f, [160, 175, 195, 210], [d, d + 6.0, d + 6.0, d])
    return np.full(len(f), d)


def synthetic_match() -> Match:
    """The demo match as a Match (same structure as io.load_match returns)."""
    f = np.arange(N)
    half = PITCH_LENGTH / 2
    rows = []
    for pid, (role, _, y, _) in HOME_PLAYERS.items():
        x = _depth_path(pid, f) - half  # home attacks left to right in period 1
        rows += [(int(i), 1, pid, HOME, x[i], y, np.nan, True, None, np.nan) for i in f]
    for pid, (role, _, y, depth) in AWAY_PLAYERS.items():  # attackers, depth from the home goal
        x = np.full(N, depth - half)
        if pid == 21:  # striker runs into the LCB's gap after the step-out
            x = np.interp(f, [40, 55], [depth, 14.0]) - half
        rows += [(int(i), 1, pid, AWAY, x[i], y, np.nan, True, None, np.nan) for i in f]
    # Ball: near the LCB at his step-out, then near the RB at his.
    bx = np.interp(f, [0, 40, 55, 120, 170, 300], [40.0, 27.0, 14.0, 35.0, 28.0, 35.0]) - half
    by = np.interp(f, [0, 40, 55, 120, 170, 300], [0.0, 6.0, 4.0, -10.0, -22.0, -15.0])
    rows += [(int(i), 1, BALL_ID, np.nan, bx[i], by[i], 0.0, True, "away team", np.nan) for i in f]
    tracking = pd.DataFrame(rows, columns=["frame", "period", "player_id", "team_id", "x", "y", "z", "is_detected",
                                           "possession_group", "possession_player_id"])
    roles = {pid: v[0] for pid, v in {**HOME_PLAYERS, **AWAY_PLAYERS}.items()}
    tracking["role"] = tracking.player_id.map(roles)
    tracking = tracking.sort_values(["frame", "player_id"], kind="stable").reset_index(drop=True)

    players = pd.DataFrame(
        [dict(player_id=pid, team_id=HOME, role=v[0], short_name=v[1], start_frame=0, end_frame=N - 1)
         for pid, v in HOME_PLAYERS.items()]
        + [dict(player_id=pid, team_id=AWAY, role=v[0], short_name=v[1], start_frame=0, end_frame=N - 1)
           for pid, v in AWAY_PLAYERS.items()])
    ev = pd.DataFrame([
        # Attackers: the Ten passes, the striker receives in the LCB's gap and shoots.
        dict(frame_start=38, frame_end=44, event_type="player_possession", player_id=23, team_id=AWAY,
             start_type="pass_reception", end_type="pass", pass_outcome="successful", last_line_break=False),
        dict(frame_start=48, frame_end=55, event_type="player_possession", player_id=21, team_id=AWAY,
             start_type="pass_reception", end_type="shot", pass_outcome=None, last_line_break=False),
        # The right-back wins the ball 0.8 s after his step-out.
        dict(frame_start=166, frame_end=172, event_type="player_possession", player_id=22, team_id=AWAY,
             start_type="pass_reception", end_type="possession_loss", pass_outcome=None, last_line_break=False),
        dict(frame_start=165, frame_end=177, event_type="on_ball_engagement", player_id=5, team_id=HOME,
             start_type=None, end_type="direct_regain", pass_outcome=None, last_line_break=False),
    ])
    ev.insert(0, "event_id", range(len(ev)))
    ev["force_backward"] = False
    phases = pd.DataFrame([dict(frame_start=0, frame_end=N, period=1, team_in_possession_id=AWAY,
                                team_out_of_possession_phase_type="low_block")])
    meta = dict(match_id=0, pitch_length=PITCH_LENGTH, pitch_width=PITCH_WIDTH, home_team_id=HOME,
                away_team_id=AWAY, home_team_name="Demo Blues", away_team_name="Demo Reds",
                home_team_side=["left_to_right", "right_to_left"], fps=FPS)
    clock = pd.Series(CLOCK_START_S + f / FPS, index=pd.Index(f, name="frame"), name="clock_s")
    return Match(match_id=0, meta=meta, players=players, tracking=tracking, events=ev, phases=phases, clock=clock)


def run() -> pd.DataFrame:
    """The analyst report on the synthetic match."""
    from .report import step_out_report

    return step_out_report(synthetic_match())
