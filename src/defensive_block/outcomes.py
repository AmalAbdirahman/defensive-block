"""Funnel stage 1 (disruption) and the independent 5 s outcome."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from . import cover as _cover
from .io import BALL_ID, FPS

log = logging.getLogger(__name__)

REGAIN_STARTS = frozenset({
    "recovery", "pass_interception", "goal_kick_interception", "throw_in_interception",
    "free_kick_interception", "corner_interception",
})
WON_END_TYPES = frozenset({"direct_regain", "indirect_regain"})
OUTCOMES = ("won_or_backward", "held_or_recycled", "exploited")


def _flag(s: pd.Series) -> pd.Series:
    """True/False columns arrive as bool, object or string; NaN is False."""
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


def disruption(step_outs: pd.DataFrame, events: pd.DataFrame, window: float = 1.5, fps: int = FPS) -> pd.DataFrame:
    """Funnel stage 1. Adds disrupted, disruption_type and disruption_frame to a copy of step_outs.

    Disrupted: within frames [t, t + window], a stepper on_ball_engagement ends with direct_regain or
    force_backward, or a stepper player_possession starts with a recovery or interception.
    """
    out = step_outs.copy()
    w = int(round(window * fps))
    eng = events[events.event_type == "on_ball_engagement"]
    eng = eng[(eng.end_type == "direct_regain") | _flag(eng.get("force_backward", pd.Series(False, index=eng.index)))]
    pos = events[(events.event_type == "player_possession") & events.start_type.isin(REGAIN_STARTS)] \
        if "start_type" in events else events.iloc[0:0]
    kinds, frames = [], []
    for r in out[["player_id", "frame"]].itertuples(index=False):
        t = int(r.frame)
        e = eng[(eng.player_id == r.player_id) & (eng.frame_end >= t) & (eng.frame_end <= t + w)]
        p = pos[(pos.player_id == r.player_id) & (pos.frame_start >= t) & (pos.frame_start <= t + w)]
        cands = [(float(f), "regain" if et == "direct_regain" else "forced_backward")
                 for f, et in zip(e.frame_end, e.end_type)] + [(float(f), "regain") for f in p.frame_start]
        if cands:
            f, k = min(cands)
            kinds.append(k)
            frames.append(f)
        else:
            kinds.append(None)
            frames.append(np.nan)
    out["disrupted"] = [k is not None for k in kinds]
    out["disruption_type"] = kinds
    out["disruption_frame"] = frames
    log.info("disruption: %d of %d step-outs", int(out.disrupted.sum()), len(out))
    return out


def _defending_on_ball(poss: pd.DataFrame, team, frame: float) -> bool:
    """Whether the last player_possession starting at or before frame belongs to the defending team (guard: a
    clearance or back-pass through the corridor is not an exploitation). False with no prior possession."""
    prev = poss[poss.frame_start <= frame]
    return bool(len(prev)) and prev.team_id.iloc[-1] == team


def outcomes(step_outs: pd.DataFrame, tracking: pd.DataFrame, events: pd.DataFrame, window: float = 5.0,
             fps: int = FPS, pitch_width: float = _cover.PITCH_WIDTH) -> pd.DataFrame:
    """Outcome within window seconds of t, independent of the cover response (never read here).

    Returns the step-out keys plus outcome ('won_or_backward', 'held_or_recycled', 'exploited'), outcome_frame,
    outcome_reason, decided by the first qualifying event in time; a same-frame tie goes to 'exploited'.

    Known limitation (v0.1): an entry is a frame inside the corridor after a frame outside it, so an off-ball run
    that is already inside the corridor at its first frame in the window does not count as a run into it.
    """
    so = step_outs[[c for c in _cover.KEY_COLS if c in step_outs.columns]]
    tr = _cover._index(tracking)
    w = int(round(window * fps))
    poss = events[events.event_type == "player_possession"].sort_values("frame_start", kind="stable")
    rows = []
    for r in so.to_dict("records"):
        t, team = int(r["frame"]), r["team_id"]
        f1 = t + w
        corr = _cover.vacated_corridor(r, tr.at(t), pitch_width)
        att = events[events.team_id.notna() & (events.team_id != team)]
        dfn = events[events.team_id == team]

        won = []
        p = dfn[(dfn.event_type == "player_possession") & (dfn.frame_start > t) & (dfn.frame_start <= f1)]
        won += [(float(f), "possession_won") for f in p.frame_start]
        e = dfn[(dfn.event_type == "on_ball_engagement") & (dfn.frame_end >= t) & (dfn.frame_end <= f1)]
        e = e[e.end_type.isin(WON_END_TYPES) | _flag(e.get("force_backward", pd.Series(False, index=e.index)))]
        won += [(float(f), "engagement_won_or_backward") for f in e.frame_end]

        exp = []
        win = tr.between(t, f1)
        for fb in _cover.entry_frames(corr, win[win.player_id == BALL_ID], t, f1):
            if not _defending_on_ball(poss, team, fb):  # guard (1.4): no clearances or back-passes
                exp.append((fb, "ball_in_corridor"))
                break
        runs = att[(att.event_type == "off_ball_run") & (att.frame_end > t) & (att.frame_start <= f1)]
        for run in runs[["player_id", "frame_start", "frame_end"]].itertuples(index=False):
            a, b = max(int(run.frame_start), t), min(int(run.frame_end), f1)
            fr = _cover.entry_frame(corr, win[(win.player_id == run.player_id) & win.frame.between(a, b)], a, b)
            if np.isfinite(fr):
                exp.append((fr, "run_into_corridor"))
        pp = att[(att.event_type == "player_possession") & (att.frame_end >= t) & (att.frame_end <= f1)]
        if "last_line_break" in pp:
            lb = pp[_flag(pp.last_line_break) & (pp.get("pass_outcome") == "successful")]
            exp += [(float(f), "last_line_break_pass") for f in lb.frame_end]
        exp += [(float(f), "shot") for f in pp[pp.end_type == "shot"].frame_end]

        fe = min(exp) if exp else (np.inf, None)
        fw = min(won) if won else (np.inf, None)
        if exp and fe[0] <= fw[0]:
            oc, (f, why) = "exploited", fe
        elif won:
            oc, (f, why) = "won_or_backward", fw
        else:
            oc, f, why = "held_or_recycled", np.nan, None
        rows.append({**r, "outcome": oc, "outcome_frame": f, "outcome_reason": why})
    return pd.DataFrame(rows, columns=list(so.columns) + ["outcome", "outcome_frame", "outcome_reason"])


def stepout_type(step_outs: pd.DataFrame, tracking, press_m: float = 5.0, closing_ms: float = 2.0,
                 lag_s: float = 0.5, smooth_frames: int = 5, fps: int = FPS) -> pd.DataFrame:
    """Press or mark at the step-out frame t (pre-registered, spec section 14). Adds to a copy of step_outs:

    dist_to_ball: stepper-to-ball distance (m) at t, raw positions (the ball, not the carrier).
    closing_speed: (d(t - lag_s) - d(t)) / lag_s (m/s, positive = closing), d on positions smoothed by a centred
        smooth_frames moving average per object over the frames available.
    type: 'press' if dist_to_ball <= press_m or closing_speed > closing_ms, else 'mark'; 'unknown' if either
        quantity is missing.
    The centred smoothing window uses frames up to t + smooth_frames // 2 (0.2 s at the defaults), as
    pre-registered; dist_to_ball itself uses raw positions at t only.
    """
    tr = _cover._index(tracking)
    lag = int(round(lag_s * fps))
    half = smooth_frames // 2
    out = step_outs.copy()
    dists, closing, kinds = [], [], []
    for r in out[["player_id", "frame"]].itertuples(index=False):
        t = int(r.frame)
        f0, f1 = t - lag - half, t + half
        win = tr.between(f0, f1)
        grid = pd.RangeIndex(f0, f1 + 1)

        def pos(pid):
            o = win[win.player_id == pid].drop_duplicates("frame").set_index("frame")[["x", "y"]].reindex(grid)
            return o, o.rolling(smooth_frames, center=True, min_periods=1).mean()

        (p_raw, p_s), (b_raw, b_s) = pos(r.player_id), pos(BALL_ID)
        d_raw = float(np.hypot(*(p_raw.loc[t] - b_raw.loc[t])))
        d_s = np.hypot(p_s.x - b_s.x, p_s.y - b_s.y)
        c = float((d_s.loc[t - lag] - d_s.loc[t]) / lag_s)
        if not (np.isfinite(d_raw) and np.isfinite(c)):
            kinds.append("unknown")
        else:
            kinds.append("press" if d_raw <= press_m or c > closing_ms else "mark")
        dists.append(d_raw)
        closing.append(c)
    out["dist_to_ball"] = dists
    out["closing_speed"] = closing
    out["type"] = kinds
    return out
