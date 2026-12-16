"""Funnel stage 2: the vacated corridor, the cover clock and the cover response."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .backline import BACK_LINE_ROLES, REFERENCE_ROLES, ROLE_GROUP
from .io import BALL_ID, FPS

log = logging.getLogger(__name__)

PITCH_WIDTH = 68.0
DEPTH_TOL = 1.5          # in-line tolerance of the step-out rule, reused as the corridor's depth margin
CB_ROLES = frozenset({"CB", "LCB", "RCB"})
GK_ROLES = frozenset({"GK"})

# Frozen 12 Dec 2026 by scripts/calibrate_cover.py on the 20 calibration clips (labels/thresholds.json).
DEFAULT_W_CB = 29.5
DEFAULT_W_FB = 12.4

KEY_COLS = ["match_id", "team_id", "player_id", "role", "role_group", "period", "frame", "block", "attack_dir", "x", "y"]


def _attrition(step, before, after, reason):
    log.info("%s: %d -> %d (%s)", step, before, after, reason)
    return dict(step=step, before=int(before), after=int(after), reason=reason)


def _sign(attack_dir) -> float:
    return 1.0 if attack_dir == "left_to_right" else -1.0


class TrackIndex:
    """Tracking sorted by frame, with fast frame-range slices. Does not modify the input."""

    def __init__(self, tracking: pd.DataFrame):
        self.df = tracking.sort_values(["frame", "player_id"], kind="stable").reset_index(drop=True)
        self.frames = self.df.frame.to_numpy()

    def between(self, f0: int, f1: int) -> pd.DataFrame:
        i0, i1 = np.searchsorted(self.frames, [f0, f1 + 1])
        return self.df.iloc[i0:i1]

    def at(self, f: int) -> pd.DataFrame:
        return self.between(f, f)


def _index(tracking) -> TrackIndex:
    return tracking if isinstance(tracking, TrackIndex) else TrackIndex(tracking)


def vacated_corridor(step_out, back_line: pd.DataFrame, pitch_width: float = PITCH_WIDTH) -> dict:
    """The corridor the stepper vacates, frozen at the step-out frame t.

    back_line: any table with frame, team_id, player_id, role, x, y (the back_line() output or tracking with
    roles); only the stepper's back-line team-mates at frame t are used.
    Returns branch ('CB' or 'FB'), sign (u = sign * x), lateral band y_lo..y_hi, line_u (reference line at t,
    stepper excluded), u_max = line_u + DEPTH_TOL, and the frozen ids: left_id / right_id (CB branch, NaN for a
    touchline side) or cb_id and side (+1 or -1, the stepper's touchline) for the FB/WB branch.

    Known limitation (v0.1): the FB/WB touchline is taken from the sign of the stepper's y at t, so a full-back
    or wing-back tucked past the centre line (3 core rows in the A-League data) gets the opposite touchline.
    """
    t, team, pid = int(step_out["frame"]), step_out["team_id"], step_out["player_id"]
    s = _sign(step_out["attack_dir"])
    y0 = float(step_out["y"])
    half = pitch_width / 2
    at = back_line[(back_line.frame == t) & (back_line.team_id == team) & (back_line.player_id != pid)]
    at = at[at.role.isin(BACK_LINE_ROLES)]
    ref = at[at.role.isin(REFERENCE_ROLES)]
    line_u = float(s * ref.x.mean()) if len(ref) else np.nan
    out = dict(frame=t, team_id=team, player_id=pid, sign=s, line_u=line_u, u_max=line_u + DEPTH_TOL,
               left_id=np.nan, right_id=np.nan, cb_id=np.nan, side=np.nan)
    if ROLE_GROUP.get(step_out["role"]) == "CB":
        left = at[at.y < y0].nlargest(1, "y")
        right = at[at.y > y0].nsmallest(1, "y")
        out.update(branch="CB",
                   y_lo=float(left.y.iloc[0]) if len(left) else -half,
                   y_hi=float(right.y.iloc[0]) if len(right) else half,
                   left_id=left.player_id.iloc[0] if len(left) else np.nan,
                   right_id=right.player_id.iloc[0] if len(right) else np.nan)
    else:
        side = 1.0 if y0 >= 0 else -1.0
        cbs = at[at.role.isin(CB_ROLES)]
        if len(cbs):
            cb = cbs.iloc[int(np.argmin((cbs.y - y0).abs().to_numpy()))]
            y_cb, cb_id = float(cb.y), cb.player_id
        else:
            y_cb, cb_id = 0.0, np.nan
        lo, hi = sorted([y_cb, side * half])
        out.update(branch="FB", y_lo=lo, y_hi=hi, cb_id=cb_id, side=side)
    return out


def inside(corridor: dict, x, y) -> np.ndarray:
    """Whether points (centred tracking x, y) lie in the frozen corridor. NaN positions are outside."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    u = corridor["sign"] * x
    with np.errstate(invalid="ignore"):
        return (y >= corridor["y_lo"]) & (y <= corridor["y_hi"]) & (u <= corridor["u_max"])


def entry_frames(corridor: dict, obj: pd.DataFrame, f0: int, f1: int) -> np.ndarray:
    """All frames in (f0, f1] where obj (one object's rows: frame, x, y) is inside the corridor and was not at the
    previous frame, in order. Missing frames count as outside."""
    grid = pd.RangeIndex(f0, f1 + 1)
    pos = obj.drop_duplicates("frame").set_index("frame")[["x", "y"]].reindex(grid)
    ins = inside(corridor, pos.x.to_numpy(), pos.y.to_numpy())
    hit = ins[1:] & ~ins[:-1]
    return grid.to_numpy()[np.flatnonzero(hit) + 1].astype(float)


def entry_frame(corridor: dict, obj: pd.DataFrame, f0: int, f1: int) -> float:
    """First entry frame (see entry_frames). NaN if none."""
    hits = entry_frames(corridor, obj, f0, f1)
    return float(hits[0]) if len(hits) else np.nan


def possession_change_frame(step_out, events: pd.DataFrame, f1: int) -> float:
    """First player_possession of the defending (stepper's) team starting in (t, f1]."""
    t = int(step_out["frame"])
    ev = events[(events.event_type == "player_possession") & (events.team_id == step_out["team_id"])
                & (events.frame_start > t) & (events.frame_start <= f1)]
    return float(ev.frame_start.min()) if len(ev) else np.nan


def cover_clock(step_out, tracking, events: pd.DataFrame, max_s: float = 3.0, corridor: dict | None = None,
                fps: int = FPS) -> dict:
    """Cover clock from t: stops at the first of possession change, ball entering the frozen corridor, or max_s."""
    tr = _index(tracking)
    t = int(step_out["frame"])
    if corridor is None:
        corridor = vacated_corridor(step_out, tr.at(t))
    cap = t + int(round(max_s * fps))
    f_pos = possession_change_frame(step_out, events, cap)
    ball = tr.between(t, cap)
    f_ball = entry_frame(corridor, ball[ball.player_id == BALL_ID], t, cap)
    stops = [(f_pos, "possession_change"), (f_ball, "ball_in_corridor"), (float(cap), "max_time")]
    f, reason = min(((f, r) for f, r in stops if np.isfinite(f)), key=lambda p: p[0])
    return dict(clock_frame=int(f), clock_s=(f - t) / fps, stop_reason=reason)


def _pos(frame_rows: pd.DataFrame, pid) -> tuple[float, float]:
    if pd.isna(pid):
        return np.nan, np.nan
    r = frame_rows[frame_rows.player_id == pid]
    return (float(r.x.iloc[0]), float(r.y.iloc[0])) if len(r) else (np.nan, np.nan)


def cover_state(step_out, corridor: dict, frame_rows: pd.DataFrame, w_cb: float, w_fb: float,
                pitch_width: float = PITCH_WIDTH) -> dict:
    """Cover at one frame (the clock-stop frame) against the frozen corridor."""
    half = pitch_width / 2
    mates = frame_rows[(frame_rows.team_id == step_out["team_id"]) & (frame_rows.player_id != step_out["player_id"])
                       & (frame_rows.player_id != BALL_ID)]
    mates = mates[~mates.role.isin(GK_ROLES)]
    if corridor["branch"] == "CB":
        yl = _pos(mates, corridor["left_id"])[1] if pd.notna(corridor["left_id"]) else -half
        yr = _pos(mates, corridor["right_id"])[1] if pd.notna(corridor["right_id"]) else half
        width = abs(yr - yl)
        w = w_cb
        cand = mates[~mates.player_id.isin([corridor["left_id"], corridor["right_id"]])]
    else:
        y_cb = _pos(mates, corridor["cb_id"])[1]
        width = abs(corridor["side"] * half - y_cb)
        w = w_fb
        cand = mates[~mates.role.isin(BACK_LINE_ROLES)]
    occ = cand[inside(corridor, cand.x.to_numpy(), cand.y.to_numpy())]
    if len(occ):
        mid = (corridor["y_lo"] + corridor["y_hi"]) / 2
        c = occ.iloc[int(np.argmin((occ.y - mid).abs().to_numpy()))]
        cover_id, cover_role = c.player_id, c.role
    else:
        cover_id, cover_role = np.nan, None
    narrow = bool(np.isfinite(width) and width < w)
    occupied = bool(len(occ))
    covered = narrow or occupied
    cover_by = "width" if narrow else ("occupied" if occupied else None)
    return dict(width_m=width, w_used=w, narrow=narrow, occupied=occupied, cover_player_id=cover_id,
                cover_role=cover_role, cover_by=cover_by, response="covered" if covered else "uncovered")


def cover(step_outs: pd.DataFrame, tracking: pd.DataFrame, events: pd.DataFrame, w_cb: float | None = None,
          w_fb: float | None = None, max_s: float = 3.0, fps: int = FPS, pitch_width: float = PITCH_WIDTH,
          disruption_window: float = 1.5) -> pd.DataFrame:
    """Stage 2 table: one row per step-out that survives funnel stage 1 (disrupted rows are removed).

    tracking needs a role column (io.load_match adds it). Columns: the step-out keys, branch, frozen corridor
    (y_lo, y_hi, line_u, u_max, left_id, right_id, cb_id), clock_frame, clock_s, stop_reason, width_t (gap or
    channel at t), width_m (at the clock stop), w_used, narrow, occupied, cover_player_id, cover_role, cover_by,
    response ('covered' or 'uncovered'). attrs["attrition"] logs the disrupted rows removed.
    """
    from .outcomes import disruption

    w_cb = DEFAULT_W_CB if w_cb is None else float(w_cb)
    w_fb = DEFAULT_W_FB if w_fb is None else float(w_fb)
    st1 = disruption(step_outs, events, window=disruption_window, fps=fps)
    keep = st1[~st1.disrupted]
    attrition = [_attrition("disruption", len(st1), len(keep), f"stepper won the ball or forced it backward within {disruption_window} s")]

    tr = _index(tracking)
    rows = []
    for r in keep.to_dict("records"):
        t = int(r["frame"])
        corr = vacated_corridor(r, tr.at(t), pitch_width)
        clock = cover_clock(r, tr, events, max_s=max_s, corridor=corr, fps=fps)
        at_t = cover_state(r, corr, tr.at(t), w_cb, w_fb, pitch_width)
        state = cover_state(r, corr, tr.at(clock["clock_frame"]), w_cb, w_fb, pitch_width)
        rows.append({**{k: r.get(k) for k in KEY_COLS},
                     **{k: corr[k] for k in ("branch", "y_lo", "y_hi", "line_u", "u_max", "left_id", "right_id", "cb_id")},
                     **clock, "width_t": at_t["width_m"], **state})
    cols = KEY_COLS + ["branch", "y_lo", "y_hi", "line_u", "u_max", "left_id", "right_id", "cb_id", "clock_frame",
                       "clock_s", "stop_reason", "width_t", "width_m", "w_used", "narrow", "occupied",
                       "cover_player_id", "cover_role", "cover_by", "response"]
    out = pd.DataFrame(rows, columns=cols)
    out.attrs["attrition"] = attrition
    return out
