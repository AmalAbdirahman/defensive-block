"""Back-line geometry per frame: depth from own goal and depth relative to the reference line."""
from __future__ import annotations

import logging

import numpy as np
import pandas as pd

from .io import BALL_ID, Match

log = logging.getLogger(__name__)

REFERENCE_ROLES = frozenset({"CB", "LCB", "RCB", "LB", "RB"})
WINGBACK_ROLES = frozenset({"LWB", "RWB"})
BACK_LINE_ROLES = REFERENCE_ROLES | WINGBACK_ROLES
ROLE_GROUP = {"CB": "CB", "LCB": "CB", "RCB": "CB", "LB": "FB", "RB": "FB", "LWB": "WB", "RWB": "WB"}
BLOCK_PHASES = frozenset({"medium_block", "low_block"})
MIN_REF_OTHERS = 3
MIN_BACK_LINE = 4

OPPOSITE = {"left_to_right": "right_to_left", "right_to_left": "left_to_right"}


def _attrition(step: str, before: int, after: int, reason: str) -> dict:
    rec = dict(step=step, before=int(before), after=int(after), reason=reason)
    log.info("%s: %d -> %d (%s)", step, before, after, reason)
    return rec


def depth_from_goal(x, direction, pitch_length):
    """Depth from own goal in metres.

    direction is the defending team's attacking direction in that period
    ('left_to_right' means its own goal is at x = -pitch_length / 2).
    Works on scalars and arrays.
    """
    x = np.asarray(x, dtype=float)
    half = np.asarray(pitch_length, dtype=float) / 2
    ltr = np.asarray(direction) == "left_to_right"
    out = np.where(ltr, x + half, half - x)
    return out.item() if out.ndim == 0 else out


def team_direction(meta: dict, team_id, period):
    """Attacking direction of team_id in period (arrays allowed)."""
    team_id = np.asarray(team_id)
    period = np.asarray(period)
    sides = meta["home_team_side"]
    home_dir = np.where(period == 1, sides[0], sides[1 if len(sides) > 1 else 0])
    away_dir = np.where(home_dir == "left_to_right", "right_to_left", "left_to_right")
    return np.where(team_id == meta["home_team_id"], home_dir, away_dir)


def roles_by_frame(match: Match) -> pd.DataFrame:
    """Player tracking rows that fall inside an on-pitch spell from the match file, with that spell's role.

    Substitutes enter from their spell's start_frame. Tracking rows outside any spell are dropped and counted.
    """
    tr = match.tracking[match.tracking.player_id != BALL_ID][["frame", "period", "player_id", "x", "y", "is_detected"]]
    spells = match.players[["player_id", "team_id", "role", "start_frame", "end_frame"]]
    merged = tr.merge(spells, on="player_id", how="inner")
    on_pitch = merged[(merged.frame >= merged.start_frame) & (merged.frame <= merged.end_frame)]
    out = on_pitch.drop(columns=["start_frame", "end_frame"]).sort_values(["frame", "player_id"]).reset_index(drop=True)
    out.attrs["attrition"] = [
        _attrition("roles_by_frame", len(tr), len(out), "player tracking rows outside an on-pitch spell in the match file")
    ]
    return out


def frame_scope(match: Match) -> pd.DataFrame:
    """Per frame: defending team and its block type from the phases of play (half-open phase intervals)."""
    ph = match.phases
    ph = ph[ph.team_out_of_possession_phase_type.notna()]
    lengths = (ph.frame_end - ph.frame_start).clip(lower=0).to_numpy()
    frames = np.concatenate([np.arange(s, e) for s, e in zip(ph.frame_start, ph.frame_end)]) if len(ph) else np.array([], int)
    tip = np.repeat(ph.team_in_possession_id.to_numpy(), lengths)
    block = np.repeat(ph.team_out_of_possession_phase_type.to_numpy(), lengths)
    home, away = match.meta["home_team_id"], match.meta["away_team_id"]
    defending = np.where(tip == home, away, home)
    out = pd.DataFrame(dict(frame=frames, defending_team_id=defending, block=block))
    return out.drop_duplicates("frame", keep="last")


def back_line(match: Match) -> pd.DataFrame:
    """Per frame and back-line player (both teams): depth, relative depth, detection and scope.

    Columns: match_id, frame, period, team_id, player_id, role, role_group, is_reference, attack_dir, x, y, depth,
    n_ref, n_back_line, rel_depth, detected, block, ball_depth, in_scope.

    rel_depth = depth minus the mean depth of the other reference-line players (CB, LCB, RCB, LB, RB) of the
    same team in that frame; NaN with fewer than 3 others. Wing-backs are measured against the reference line
    but never part of it.

    in_scope: the row's team is out of possession in medium_block or low_block, the ball is at most half the
    pitch length from its goal, the team has at least 4 back-line players (at least 3 reference) on the pitch,
    and rel_depth is defined. Out-of-scope rows are kept so step-out look-back and visibility windows can
    see them; attrition of in-scope frames is in attrs["attrition"] and attrs["frames"].
    """
    meta = match.meta
    L = meta["pitch_length"]
    roles = roles_by_frame(match)
    attrition = list(roles.attrs["attrition"])

    bl = roles[roles.role.isin(BACK_LINE_ROLES)].copy()
    bl["is_reference"] = bl.role.isin(REFERENCE_ROLES)
    bl["role_group"] = bl.role.map(ROLE_GROUP)
    bl["attack_dir"] = team_direction(meta, bl.team_id.to_numpy(), bl.period.to_numpy())
    bl["depth"] = depth_from_goal(bl.x.to_numpy(), bl.attack_dir.to_numpy(), L)

    ref_depth = bl.depth.where(bl.is_reference, 0.0)
    g = bl.assign(_rd=ref_depth, _r=bl.is_reference.astype(int)).groupby(["frame", "team_id"])
    ref_sum = g._rd.transform("sum")
    bl["n_ref"] = g._r.transform("sum").astype(int)
    bl["n_back_line"] = g.player_id.transform("size").astype(int)
    others = bl.n_ref - bl.is_reference.astype(int)
    other_mean = (ref_sum - ref_depth) / others.where(others > 0)
    bl["rel_depth"] = (bl.depth - other_mean).where(others >= MIN_REF_OTHERS)
    bl = bl.rename(columns={"is_detected": "detected"})

    # Scope per frame.
    scope = frame_scope(match)
    ball = match.tracking[match.tracking.player_id == BALL_ID][["frame", "x"]].rename(columns={"x": "ball_x"})
    bl = bl.merge(scope, on="frame", how="left").merge(ball, on="frame", how="left")
    ball_dir = team_direction(meta, bl.team_id.to_numpy(), bl.period.to_numpy())
    bl["ball_depth"] = depth_from_goal(bl.ball_x.to_numpy(), ball_dir, L)
    defending = (bl.defending_team_id == bl.team_id).to_numpy()
    bl["block"] = bl.block.where(defending)

    in_block = defending & bl.block.isin(BLOCK_PHASES).to_numpy()
    ball_ok = in_block & (bl.ball_depth <= L / 2).to_numpy()
    shape_ok = ball_ok & (bl.n_back_line >= MIN_BACK_LINE).to_numpy() & (bl.n_ref >= MIN_REF_OTHERS).to_numpy()
    bl["in_scope"] = shape_ok & bl.rel_depth.notna().to_numpy()

    # Frame-level attrition, one defending team per frame.
    def n_frames(mask):
        return int(bl.loc[mask, "frame"].nunique())

    tracked = int(match.tracking.frame.nunique())
    attrition += [
        _attrition("frames_in_block", tracked, n_frames(in_block), "frames where the team out of possession is in medium_block or low_block"),
        _attrition("frames_ball_in_half", n_frames(in_block), n_frames(ball_ok), "ball beyond half the pitch length from the defending goal, or ball position missing"),
        _attrition("frames_back_line", n_frames(ball_ok), n_frames(shape_ok), "fewer than 4 back-line players or fewer than 3 reference-line players"),
        _attrition("rows_rel_depth", int(shape_ok.sum()), int(bl.in_scope.sum()), "player rows with fewer than 3 other reference-line players"),
    ]
    frames_by_block = bl[shape_ok].drop_duplicates("frame").block.value_counts().to_dict()

    bl.insert(0, "match_id", match.match_id)
    cols = ["match_id", "frame", "period", "team_id", "player_id", "role", "role_group", "is_reference", "attack_dir", "x", "y",
            "depth", "n_ref", "n_back_line", "rel_depth", "detected", "block", "ball_depth", "in_scope"]
    bl = bl[cols].sort_values(["frame", "team_id", "player_id"]).reset_index(drop=True)
    bl.attrs["attrition"] = attrition
    bl.attrs["frames"] = dict(in_scope=n_frames(shape_ok), **{str(k): int(v) for k, v in frames_by_block.items()})
    bl.attrs["pitch"] = dict(length=L, width=meta["pitch_width"])
    return bl
