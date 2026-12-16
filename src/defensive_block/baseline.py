"""The no-step-out baseline: is a vacated corridor exploited more often after a step-out than the same corridor
when nobody steps out?

Control anchors are quiet in-scope moments (no back-line player more than 1.5 m ahead of the line from 2 s before
to 5 s after, no step-out by the team within 5 s), every 2.0 s. At each anchor every back-line player is a
would-be stepper: his corridor is frozen exactly as for a real step-out, the same visibility rule applies, and the
unchanged 5 s outcome decides whether the corridor was exploited. Step-outs and controls are compared within
strata of role group, block, ball depth and possession, with match-cluster bootstrap intervals.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
import pandas as pd

from . import robustness
from .backline import BACK_LINE_ROLES
from .cover import vacated_corridor
from .io import FPS
from .stepouts import core_visibility, detected_frames

DEPTH_BANDS = (25.0, 35.0)
STRATA = ["block", "depth_band", "att_poss"]  # within each role group
GROUPS = ("CB", "FB/WB")


def depth_band(ball_depth) -> np.ndarray:
    """'<25', '25-35' or '>=35' (metres from the defending goal); NaN stays NaN."""
    d = np.asarray(ball_depth, dtype=float)
    out = np.where(d < DEPTH_BANDS[0], "<25", np.where(d < DEPTH_BANDS[1], "25-35", ">=35")).astype(object)
    out[np.isnan(d)] = np.nan
    return out


def role_grp(role_group: pd.Series) -> pd.Series:
    return role_group.where(role_group == "CB", "FB/WB")


def attacking_in_possession(events: pd.DataFrame, team, frames) -> np.ndarray:
    """Whether a player_possession event of the other team spans each frame (frame_start <= f <= frame_end)."""
    pp = events[(events.event_type == "player_possession") & events.team_id.notna() & (events.team_id != team)]
    s, e = pp.frame_start.to_numpy(float), pp.frame_end.to_numpy(float)
    f = np.asarray(frames, dtype=float)[:, None]
    return ((s[None, :] <= f) & (f <= e[None, :])).any(axis=1) if len(pp) else np.zeros(len(f), bool)


def control_anchors(back_line: pd.DataFrame, step_outs: pd.DataFrame, every_s: float = 2.0, quiet_m: float = 1.5,
                    before_s: float = 2.0, after_s: float = 5.0, exclusion_s: float = 5.0, fps: int = FPS,
                    quiet_roles=None, exclude: str = "both") -> pd.DataFrame:
    """Quiet in-scope anchor frames per defending team.

    back_line: backline.back_line() output. step_outs: every detected step-out (any visibility) with team_id and
    frame. Defaults are the primary baseline: quiet over every back-line player in [a - before_s, a + after_s]
    and no step-out with |a - t| <= exclusion_s. The past-only check uses after_s=0, quiet_roles=REFERENCE_ROLES
    and exclude="past" (only step-outs with 0 <= a - t <= exclusion_s remove an anchor).
    Returns frame, team_id, ordered by team and frame; attrs["attrition"] logs each filter.
    """
    if exclude not in ("both", "past"):
        raise ValueError("exclude must be 'both' or 'past'")
    every, before, after, excl = (int(round(v * fps)) for v in (every_s, before_s, after_s, exclusion_s))
    rows, attr = [], dict(grid=0, in_scope=0, quiet=0, away_from_step_outs=0)
    for team, g in back_line.groupby("team_id"):
        f0, f1 = int(g.frame.min()), int(g.frame.max())
        grid = pd.RangeIndex(f0, f1 + 1)
        q = g if quiet_roles is None else g[g.role.isin(quiet_roles)]
        top = q.groupby("frame").rel_depth.max().reindex(grid)
        # max over [a - before, a + after], missing frames ignored: backward max over [a - before, a] and forward
        # max over [a, a + after] (reversed rolling), so windows truncated by the data's edges still count.
        back = top.rolling(before + 1, min_periods=1).max()
        fwd = top[::-1].rolling(after + 1, min_periods=1).max()[::-1]
        win = pd.concat([back, fwd], axis=1).max(axis=1, skipna=True)
        scope = g[g.in_scope].frame.unique()
        cand = grid[(grid % every) == 0]
        attr["grid"] += len(cand)
        cand = cand[np.isin(cand, scope)]
        attr["in_scope"] += len(cand)
        cand = cand[(win.reindex(cand) <= quiet_m).to_numpy()]
        attr["quiet"] += len(cand)
        t = step_outs.loc[step_outs.team_id == team, "frame"].to_numpy(int)
        if len(t):
            d = cand.to_numpy()[:, None] - t[None, :]
            near = ((np.abs(d) <= excl) if exclude == "both" else ((d >= 0) & (d <= excl))).any(axis=1)
            cand = cand[~near]
        attr["away_from_step_outs"] += len(cand)
        rows += [(int(f), team) for f in cand]
    out = pd.DataFrame(rows, columns=["frame", "team_id"])
    out.attrs["attrition"] = attr
    return out


def control_corridors(anchors: pd.DataFrame, back_line: pd.DataFrame, det_frames: dict | None = None,
                      window_s: tuple[float, float] = (-0.5, 1.5), visibility_min: float = 0.85,
                      fps: int = FPS) -> pd.DataFrame:
    """One row per anchor and back-line player of the defending team: the step-out key columns (so outcomes.outcomes
    and cover.vacated_corridor accept it), ball_depth, the frozen corridor (branch, y_lo, y_hi, u_max) and the core
    visibility columns.

    Asymmetry with real step-outs (as pre-registered): controls get the same core visibility rule but no
    detected-start check, since a would-be stepper has no movement start to check."""
    det_frames = detected_frames(back_line) if det_frames is None else det_frames
    w0, w1 = int(round(window_s[0] * fps)), int(round(window_s[1] * fps))
    bl = back_line[back_line.role.isin(BACK_LINE_ROLES)]
    at = bl[bl.frame.isin(set(anchors.frame))]
    by = {k: g for k, g in at.groupby(["frame", "team_id"])}
    rows = []
    for a in anchors.itertuples(index=False):
        g = by.get((a.frame, a.team_id))
        if g is None:
            continue
        for r in g.itertuples(index=False):
            key = dict(match_id=r.match_id, team_id=r.team_id, player_id=r.player_id, role=r.role,
                       role_group=r.role_group, period=r.period, frame=int(a.frame), block=r.block,
                       attack_dir=r.attack_dir, x=r.x, y=r.y)
            corr = vacated_corridor(key, g)
            mates = g[g.player_id != r.player_id]
            vis = core_visibility(det_frames, mates, r.player_id, r.y, r.role_group, int(a.frame),
                                  (int(a.frame) + w0, int(a.frame) + w1), visibility_min)
            rows.append(dict(key, ball_depth=r.ball_depth, rel_depth=r.rel_depth, branch=corr["branch"], y_lo=corr["y_lo"],
                             y_hi=corr["y_hi"], u_max=corr["u_max"], **vis))
    return pd.DataFrame(rows)


def add_strata(df: pd.DataFrame) -> pd.DataFrame:
    """Adds grp (CB or FB/WB) and depth_band; expects role_group, block, ball_depth and att_poss."""
    return df.assign(grp=role_grp(df.role_group), depth_band=depth_band(df.ball_depth))


def control_weights(steps: pd.DataFrame, ctrls: pd.DataFrame, strata=STRATA) -> pd.Series:
    """Weights for control rows so that, within each role group, the weighted stratum distribution of controls
    equals the step-outs' distribution over the strata that have controls. Controls in strata without
    step-outs get weight 0. Weights sum to 1 within each role group."""
    keys = ["grp"] + list(strata)
    sn = steps.groupby(keys).size().rename("n_step")
    cn = ctrls.groupby(keys).size().rename("n_ctrl")
    j = pd.concat([sn, cn], axis=1).fillna(0)
    j = j[(j.n_step > 0) & (j.n_ctrl > 0)]
    j["share"] = j.n_step / j.groupby(level="grp").n_step.transform("sum")
    j["w"] = j.share / j.n_ctrl
    w = ctrls.join(j.w, on=keys).w.fillna(0.0)
    return w


def matched_rates(steps: pd.DataFrame, ctrls: pd.DataFrame, strata=STRATA) -> dict:
    """Exploited rate for step-outs and stratum-matched controls, and their difference, by role group.
    Step-outs in strata without controls are dropped (n_dropped_*)."""
    keys = ["grp"] + list(strata)
    have = set(map(tuple, ctrls[keys].drop_duplicates().to_numpy().tolist()))
    used = steps[[tuple(k) in have for k in steps[keys].to_numpy().tolist()]] if len(steps) else steps
    w = control_weights(used, ctrls, strata)
    out = {}
    for g in GROUPS:
        s = used[used.grp == g]
        c = ctrls.grp == g
        rs = s.exploited.mean() if len(s) else np.nan
        rc = float((w[c] * ctrls.loc[c, "exploited"]).sum()) if w[c].sum() > 0 else np.nan
        out[f"step_{g}"] = rs
        out[f"control_{g}"] = rc
        out[f"diff_{g}"] = rs - rc
        out[f"n_step_{g}"] = len(s)
        out[f"n_dropped_{g}"] = int((steps.grp == g).sum() - len(s))
        out[f"n_control_{g}"] = int(c.sum())
    return out


def logit_terms(df: pd.DataFrame) -> dict:
    """exploited ~ step_out + cb + step_out x cb + medium_block + ball_depth, unweighted (spec section 12).

    Attacking possession is not a term here: it enters through the matched strata (STRATA), not the regression.
    """
    names = ["intercept", "step_out", "cb", "step_out_x_cb", "medium_block", "ball_depth"]
    st = df.is_step.to_numpy(float)
    cb = (df.grp == "CB").to_numpy(float)
    X = np.column_stack([np.ones(len(df)), st, cb, st * cb, (df.block == "medium_block").to_numpy(float),
                         df.ball_depth.to_numpy(float)])
    b = robustness.fit_logit(X, df.exploited.to_numpy(float))
    return {f"logit_{k}": (np.nan if b is None else v) for k, v in zip(names, b if b is not None else [0] * 6)}


def combined(steps: pd.DataFrame, ctrls: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([steps.assign(is_step=True), ctrls.assign(is_step=False)], ignore_index=True)


def stat(df: pd.DataFrame, with_logit: bool = True) -> dict:
    """matched_rates (and the regression) on a combined step-out + control table (is_step marks the rows)."""
    out = matched_rates(df[df.is_step], df[~df.is_step])
    if with_logit:
        out.update(logit_terms(df))
    return out


def bootstrap(steps: pd.DataFrame, ctrls: pd.DataFrame, n: int = 1000, seed: int = 0,
              stat_fn: Callable[[pd.DataFrame], dict] = stat) -> pd.DataFrame:
    """Match-cluster bootstrap: step-outs and controls are resampled together, whole matches at a time."""
    return robustness.match_cluster_bootstrap(combined(steps, ctrls), stat_fn, n=n, seed=seed)
