"""Genuine back-line step-outs, with camera visibility."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .backline import roles_by_frame
from .io import FPS, Match

log = logging.getLogger(__name__)

NEIGHBOURS = {"CB": 2, "FB": 1, "WB": 1}
# SkillCorner "Midfield" position group. In a 4-4-2 the two central midfielders are LM / RM; LW / RW are wide.
CENTRAL_MIDFIELD_ROLES = frozenset({"DM", "LDM", "RDM", "LM", "RM", "AM"})


def _attrition(step, before, after, reason):
    log.info("%s: %d -> %d (%s)", step, before, after, reason)
    return dict(step=step, before=int(before), after=int(after), reason=reason)


def _baseline_detected(s: pd.DataFrame, t: int, lookback: int) -> bool:
    """Whether the player is detected at the frames of W = [t - lookback, t) where min rel_depth and min depth are
    taken (first such frame on ties). Missing frames are skipped, as in the rolling minima."""
    w = s.loc[t - lookback:t - 1]
    if w.rel_depth.isna().all() or w.depth.isna().all():
        return False
    det = w.detected.eq(True)  # NaN (missing frame) is not detected
    return bool(det.at[w.rel_depth.idxmin()] and det.at[w.depth.idxmin()])


def _player_candidates(g: pd.DataFrame, threshold, forward, baseline, lookback, use_forward: bool,
                       baseline_detected: bool = False) -> np.ndarray:
    """Onset frames for one player, on a full frame grid so windows are in time, not rows."""
    f0, f1 = int(g.frame.iloc[0]), int(g.frame.iloc[-1])
    grid = pd.RangeIndex(f0, f1 + 1)
    s = g.set_index("frame")[["rel_depth", "depth", "in_scope", "detected"]].reindex(grid)
    rel, depth = s.rel_depth, s.depth
    # Window W = [t - lookback, t): rolling over the previous `lookback` frames, NaN (missing frames) ignored.
    min_rel = rel.rolling(lookback, min_periods=1).min().shift(1)
    min_depth = depth.rolling(lookback, min_periods=1).min().shift(1)
    # t is the frame where rel_depth first reaches the threshold (the previous frame is below it or missing);
    # the in-line and forward conditions are checked at that frame only.
    crossing = (rel >= threshold) & ~(rel.shift(1) >= threshold)
    onset = crossing & (min_rel < baseline)
    if use_forward:
        onset &= (depth - min_depth) >= forward
    onset &= s.in_scope.eq(True)
    frames = grid[onset.to_numpy()].to_numpy()
    if baseline_detected:
        frames = np.asarray([t for t in frames if _baseline_detected(s, int(t), lookback)], dtype=int)
    return frames


def _refractory(frames: np.ndarray, gap: int) -> np.ndarray:
    kept, last = [], None
    for f in frames:
        if last is None or f - last >= gap:
            kept.append(f)
            last = f
    return np.asarray(kept, dtype=int)


def _detected_share(det_frames: dict, pid, lo: int, hi: int) -> float:
    frames = det_frames.get(pid)
    if frames is None:
        return 0.0
    n = hi - lo + 1
    i0, i1 = np.searchsorted(frames, [lo, hi + 1])
    return (i1 - i0) / n


def detected_frames(bl: pd.DataFrame) -> dict:
    """player_id -> sorted frames in which the player is detected (input to core_visibility)."""
    return {pid: np.sort(g.frame.to_numpy()) for pid, g in bl.loc[bl.detected, ["player_id", "frame"]].groupby("player_id")}


def core_visibility(det_frames: dict, mates: pd.DataFrame, pid, y: float, role_group: str, t: int,
                    window: tuple[int, int], visibility_min: float = 0.85) -> dict:
    """The core visibility rule for one (would-be) stepper at frame t.

    mates: the stepper's back-line team-mates at t (frame rows with player_id and y). Adjacent neighbours are the
    nearest by lateral y (2 for a CB, 1 for an FB or WB). window: (lo, hi) frames, inclusive. Frames missing from
    tracking count as undetected.
    """
    k = NEIGHBOURS[role_group]
    nb = mates.assign(dy=(mates.y - y).abs()).nsmallest(k, "dy").player_id.tolist()
    lo, hi = window
    s_det = _detected_share(det_frames, pid, lo, hi)
    nb_det = [_detected_share(det_frames, n, lo, hi) for n in nb]
    nb_min = min(nb_det) if nb_det else np.nan
    return dict(n_neighbours=len(nb), neighbour_ids=tuple(nb), stepper_det=s_det, neighbour_det_min=nb_min,
                stepper_visible=s_det >= visibility_min,
                core_visible=bool(s_det >= visibility_min and len(nb) == k and nb_min >= visibility_min))


def step_outs(
    bl: pd.DataFrame,
    threshold: float = 4.0,
    forward: float = 2.5,
    baseline: float = 1.5,
    lookback_s: float = 2.0,
    refractory_s: float = 5.0,
    fps: int = FPS,
    visibility_window_s: tuple[float, float] = (-0.5, 1.5),
    visibility_min: float = 0.85,
    baseline_detected: bool = True,
) -> pd.DataFrame:
    """One row per step-out, with visibility columns.

    A step-out at frame t: rel_depth(t) >= threshold, min rel_depth over [t - lookback_s, t) < baseline,
    depth(t) - min depth over that window >= forward, t is the frame where rel_depth first reaches the threshold
    (previous frame below it or missing), t is in scope, the player is detected at the window frames where
    min rel_depth and min depth are taken (baseline_detected; checked before the refractory rule),
    and the same player has no kept step-out in the previous refractory_s.

    Visibility: share of frames from t + visibility_window_s[0] to t + visibility_window_s[1] in which the
    stepper and its adjacent back-line team-mates (nearest by lateral y at t: 2 for CB, 1 for FB or WB) are
    detected; frames missing from tracking count as undetected. core_visible needs every one >= visibility_min.
    attrs["attrition"] holds counts without the forward rule, with it, and after the refractory rule.
    """
    lookback = int(round(lookback_s * fps))
    gap = int(round(refractory_s * fps))
    w0, w1 = int(round(visibility_window_s[0] * fps)), int(round(visibility_window_s[1] * fps))

    rel_only, fwd, base, kept = [], [], [], []
    for (team, pid), g in bl.sort_values("frame").groupby(["team_id", "player_id"], sort=False):
        if not g.in_scope.any():
            continue
        a = _player_candidates(g, threshold, forward, baseline, lookback, use_forward=False)
        b = _player_candidates(g, threshold, forward, baseline, lookback, use_forward=True)
        c = _player_candidates(g, threshold, forward, baseline, lookback, use_forward=True,
                               baseline_detected=True) if baseline_detected else b
        rel_only.append(len(_refractory(a, gap)))
        fwd.append(len(b))
        base.append(len(c))
        kept += [(team, pid, f) for f in _refractory(c, gap)]

    n_rel = sum(rel_only)
    n_fwd = sum(fwd)
    n_base = sum(base)
    attrition = [
        _attrition("relative_depth_only", n_rel, n_rel, f"crossings of rel_depth >= {threshold} after < {baseline} within {lookback_s} s, refractory applied"),
        _attrition("forward_rule", n_rel, n_fwd, f"own depth gain < {forward} m over the window (before refractory)"),
        _attrition("baseline_detected", n_fwd, n_base, "stepper not detected at the window frame of min rel_depth or min depth (before refractory)"
                   if baseline_detected else "not applied"),
        _attrition("refractory", n_base, len(kept), f"repeat by the same player within {refractory_s} s"),
    ]

    cols = ["match_id", "team_id", "player_id", "role", "role_group", "period", "frame", "block", "attack_dir", "x", "y",
            "depth", "rel_depth", "forward_m", "ball_depth", "n_neighbours", "neighbour_ids", "stepper_det",
            "neighbour_det_min", "stepper_visible", "core_visible"]
    if not kept:
        out = pd.DataFrame(columns=cols)
        out.attrs["attrition"] = attrition
        return out

    keyed = bl.set_index(["team_id", "player_id", "frame"]).sort_index()
    det_frames = detected_frames(bl)
    by_frame = {f: g for f, g in bl[bl.frame.isin({f for _, _, f in kept})].groupby("frame")}

    rows = []
    for team, pid, t in kept:
        r = keyed.loc[(team, pid, t)]
        prev = keyed.loc[(team, pid)]
        window = prev[(prev.index >= t - lookback) & (prev.index < t)]
        mates = by_frame[t]
        mates = mates[(mates.team_id == team) & (mates.player_id != pid)]
        vis = core_visibility(det_frames, mates, pid, r.y, r.role_group, t, (t + w0, t + w1), visibility_min)
        rows.append(
            dict(
                match_id=r.match_id, team_id=team, player_id=pid, role=r.role, role_group=r.role_group,
                period=r.period, frame=t, block=r.block, attack_dir=r.attack_dir, x=r.x, y=r.y, depth=r.depth, rel_depth=r.rel_depth,
                forward_m=r.depth - window.depth.min(), ball_depth=r.ball_depth, **vis,
            )
        )
    out = pd.DataFrame(rows, columns=cols).sort_values(["frame", "player_id"]).reset_index(drop=True)
    attrition.append(_attrition("visibility", len(out), int(out.core_visible.sum()),
                                f"stepper or adjacent neighbour(s) detected in < {visibility_min:.0%} of window frames"))
    out.attrs["attrition"] = attrition
    return out


def midfield_detection(so: pd.DataFrame, match: Match, window_s: tuple[float, float] = (-0.5, 1.5), fps: int = FPS) -> pd.DataFrame:
    """Add the nearest central midfielder (same team, on the pitch at t) and his detection share. Logged, not filtered."""
    out = so.copy()
    if out.empty:
        out["cm_id"] = pd.Series(dtype=float)
        out["cm_det"] = pd.Series(dtype=float)
        return out
    rf = roles_by_frame(match)
    cm = rf[rf.role.isin(CENTRAL_MIDFIELD_ROLES)]
    cm_at = cm[cm.frame.isin(set(out.frame))]
    det = {pid: np.sort(g.frame.to_numpy()) for pid, g in cm[cm.is_detected].groupby("player_id")}
    w0, w1 = int(round(window_s[0] * fps)), int(round(window_s[1] * fps))
    ids, shares = [], []
    for r in out.itertuples():
        c = cm_at[(cm_at.frame == r.frame) & (cm_at.team_id == r.team_id)]
        if c.empty:
            ids.append(np.nan)
            shares.append(np.nan)
            continue
        d2 = (c.x - r.x) ** 2 + (c.y - r.y) ** 2
        pid = int(c.player_id.to_numpy()[np.argmin(d2.to_numpy())])
        ids.append(pid)
        shares.append(_detected_share(det, pid, r.frame + w0, r.frame + w1))
    out["cm_id"] = ids
    out["cm_det"] = shares
    out.attrs = dict(so.attrs)
    return out
