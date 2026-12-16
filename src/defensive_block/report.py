"""Analyst report: every step-out in one match, one row each, ready for video review.

Composes the locked pipeline (back_line, step_outs, disruption, outcomes, stepout_type) with its defaults. Adds no
threshold and no rule. It lists moments for review; it does not rank teams or players.
"""
from __future__ import annotations

import argparse
import logging
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import backline, io, outcomes, stepouts
from .cover import PITCH_WIDTH, TrackIndex, vacated_corridor
from .io import FPS, Match

log = logging.getLogger(__name__)

KEY = ["match_id", "player_id", "frame"]
COLUMNS = ["match_id", "team_id", "team", "period", "clock", "player_id", "player", "role", "block", "type",
           "dist_to_ball", "disrupted", "disruption_type", "outcome", "exploit_event", "exploit_clock",
           "exploit_after_s", "core_visible", "frame"]
PERIOD_START_S = {1: 0.0, 2: 45 * 60.0, 3: 90 * 60.0, 4: 105 * 60.0}


def format_clock(seconds) -> str:
    """Game clock in seconds to 'mm:ss' (minutes run past 59, as on a match clock); '' when missing."""
    if seconds is None or not np.isfinite(seconds):
        return ""
    s = int(math.floor(float(seconds) + 1e-9))
    return f"{s // 60:02d}:{s % 60:02d}"


def match_clock(match: Match, frames) -> list[float]:
    """Game clock (s) at each frame: the tracking timestamp when loaded, else seconds since the period's first
    tracked frame plus the period's nominal start (45:00 for period 2)."""
    frames = [int(f) for f in frames]
    if match.clock is not None and len(match.clock):
        return [float(match.clock.get(f, np.nan)) for f in frames]
    tr = match.tracking[["frame", "period"]].drop_duplicates("frame").set_index("frame").period
    first = tr.reset_index().groupby("period").frame.min()
    out = []
    for f in frames:
        p = tr.get(f)
        out.append(np.nan if p is None else PERIOD_START_S.get(int(p), 0.0) + (f - first[p]) / FPS)
    return out


def step_out_report(match: Match, team_id=None) -> pd.DataFrame:
    """One row per step-out in the match (or by team_id when given), in time order. Columns: COLUMNS.

    attrs["attrition"] records the team filter. Outcomes are reported for every row, disrupted or not, and for
    rows outside the core-visible sample (core_visible says which); the README results use the core sample only.
    """
    so = stepouts.step_outs(backline.back_line(match))
    before = len(so)
    if team_id is not None:
        so = so[so.team_id == team_id]
    attrition = [dict(step="team_filter", before=before, after=len(so),
                      reason="step-outs by other teams" if team_id is not None else "no team filter")]
    log.info("report %s: %s", match.match_id, attrition[0])
    if so.empty:
        out = pd.DataFrame(columns=COLUMNS)
        out.attrs["attrition"] = attrition
        return out

    so = so.reset_index(drop=True)
    idx = TrackIndex(match.tracking)
    st1 = outcomes.disruption(so, match.events)
    oc = outcomes.outcomes(so, idx, match.events, pitch_width=match.meta.get("pitch_width", PITCH_WIDTH))
    ty = outcomes.stepout_type(so, idx)
    d = (st1.merge(oc[KEY + ["outcome", "outcome_frame", "outcome_reason"]], on=KEY, how="left")
            .merge(ty[KEY + ["dist_to_ball", "type"]], on=KEY, how="left"))

    names = match.players.drop_duplicates("player_id").set_index("player_id").short_name
    teams = {match.meta.get("home_team_id"): match.meta.get("home_team_name"),
             match.meta.get("away_team_id"): match.meta.get("away_team_name")}
    exploited = d.outcome == "exploited"
    out = pd.DataFrame({
        "match_id": d.match_id,
        "team_id": d.team_id,
        "team": d.team_id.map(teams),
        "period": d.period,
        "clock": [format_clock(s) for s in match_clock(match, d.frame)],
        "player_id": d.player_id,
        "player": d.player_id.map(names),
        "role": d.role,
        "block": d.block.str.replace("_block", "", regex=False),
        "type": d["type"],
        "dist_to_ball": d.dist_to_ball.round(1),
        "disrupted": d.disrupted.astype(bool),
        "disruption_type": d.disruption_type.fillna(""),
        "outcome": d.outcome,
        "exploit_event": d.outcome_reason.where(exploited, "").fillna(""),
        "exploit_clock": [format_clock(s) if e else "" for s, e in
                          zip(match_clock(match, d.outcome_frame.fillna(d.frame)), exploited)],
        "exploit_after_s": ((d.outcome_frame - d.frame) / FPS).where(exploited).round(1),
        "core_visible": d.core_visible.astype(bool),
        "frame": d.frame.astype(int),
    })[COLUMNS].sort_values(["period", "frame"], kind="stable").reset_index(drop=True)
    out.attrs["attrition"] = attrition
    return out


def render_clips(match: Match, rep: pd.DataFrame, folder) -> list[Path]:
    """One GIF per report row (t - 2 s to t + 3 s) with the frozen corridor shaded, via viz.animate_step_out."""
    from .viz import animate_step_out  # matplotlib animation only when asked for

    folder = Path(folder)
    if rep.empty:
        return []
    so = stepouts.step_outs(backline.back_line(match)).set_index(KEY)
    idx = TrackIndex(match.tracking)
    paths = []
    for r in rep.itertuples(index=False):
        row = dict(so.loc[(r.match_id, r.player_id, r.frame)], match_id=r.match_id, player_id=r.player_id,
                   frame=r.frame)
        corr = vacated_corridor(row, idx.at(r.frame), match.meta.get("pitch_width", PITCH_WIDTH))
        name = re.sub(r"[^A-Za-z0-9_.-]", "", f"P{r.period}_{r.clock.replace(':', '')}_{r.role}_{r.player_id}")
        title = f"{r.clock}  {r.player} ({r.role}), {r.block} block, {r.type}: {r.outcome}"
        paths.append(animate_step_out(match, row, folder / f"{name}.gif", title=title, corridor=corr))
    return paths


def print_report(rep: pd.DataFrame, header: str) -> None:
    print(f"{header}: {len(rep)} step-outs ({int(rep.core_visible.sum()) if len(rep) else 0} core visible)")
    if len(rep):
        cols = ["period", "clock", "player", "role", "block", "type", "disrupted", "outcome", "exploit_event",
                "core_visible"]
        print(rep[cols].to_string(index=False))


def write_outputs(match: Match, rep: pd.DataFrame, out: str | None, clips: bool, default_stem: str) -> None:
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        rep.to_csv(out, index=False)
        print(f"Written {out}")
    if clips:
        base = Path(out) if out else Path("outputs") / default_stem
        folder = base.with_name(base.stem + "_clips")
        paths = render_clips(match, rep, folder)
        print(f"Clips: {len(paths)} GIFs in {folder}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m defensive_block", description="Defensive Block Engine commands.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report", help="every step-out in one match, one row each, for video review")
    r.add_argument("--match", required=True, type=int, help="SkillCorner match id (folder under data/matches)")
    r.add_argument("--team", type=int, help="only this team's step-outs")
    r.add_argument("-o", "--out", help="write the table to this CSV")
    r.add_argument("--clips", action="store_true", help="also render one GIF per row (slow)")
    r.add_argument("--data-dir", default="data")
    dm = sub.add_parser("demo", help="run the pipeline on a synthetic match (no download needed)")
    dm.add_argument("-o", "--out", help="write the table to this CSV")
    dm.add_argument("--clips", action="store_true", help="also render one GIF per row")
    args = ap.parse_args(argv)

    if args.cmd == "demo":
        from . import demo

        m = demo.synthetic_match()
        rep = step_out_report(m)
        print_report(rep, "Demo on a synthetic match (not real data)")
        write_outputs(m, rep, args.out, args.clips, "demo")
        return 0

    try:
        m = io.load_match(args.match, args.data_dir)
    except FileNotFoundError:
        print(f"Match {args.match} not found under {args.data_dir}/matches. Run scripts/download_data.py first.",
              file=sys.stderr)
        return 1
    rep = step_out_report(m, team_id=args.team)
    head = f"Match {args.match}" + (f", team {args.team}" if args.team is not None else "")
    print_report(rep, head)
    stem = f"report_{args.match}" + (f"_{args.team}" if args.team is not None else "")
    write_outputs(m, rep, args.out, args.clips, stem)
    return 0
