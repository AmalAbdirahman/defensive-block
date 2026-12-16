#!/usr/bin/env python3
"""Press or mark: distance to the ball and closing speed at the step-out frame, for the core step-outs.

Reads outputs/funnel.csv (core step-outs with disruption). Writes outputs/stepout_type.csv and prints, by CB
against FB/WB: median distance to the ball, share within 5.0 m, press / mark / unknown shares, and the 1.5 s
disruption rate within each type.

Usage: python scripts/run_stepout_type.py [--data-dir data]
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from defensive_block import io, outcomes
from defensive_block.cover import TrackIndex


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    args = ap.parse_args()
    f = pd.read_csv("outputs/funnel.csv")
    parts = []
    for mid, g in f.groupby("match_id"):
        m = io.load_match(mid, args.data_dir)
        parts.append(outcomes.stepout_type(g.reset_index(drop=True), TrackIndex(m.tracking)))
    d = pd.concat(parts, ignore_index=True)
    d["grp"] = d.role_group.where(d.role_group == "CB", "FB/WB")
    d["dis"] = d.disrupted.astype(str).str.lower().isin({"true", "1"})
    Path("outputs").mkdir(exist_ok=True)
    d.drop(columns=["neighbour_ids"], errors="ignore").to_csv("outputs/stepout_type.csv", index=False)

    print(f"Core step-outs: {len(d)}")
    for g, x in [*d.groupby("grp"), ("all", d)]:
        known = x.dist_to_ball.notna()
        print(f"\n== {g} (n = {len(x)}) ==")
        print(f"median dist_to_ball {x.dist_to_ball.median():.1f} m (IQR {x.dist_to_ball.quantile(.25):.1f} to "
              f"{x.dist_to_ball.quantile(.75):.1f}); within 5.0 m {int((x.dist_to_ball <= 5).sum())}/{int(known.sum())} "
              f"= {(x.dist_to_ball[known] <= 5).mean():.1%}; median closing speed {x.closing_speed.median():.1f} m/s")
        for k in ("press", "mark", "unknown"):
            y = x[x.type == k]
            dr = f"{int(y.dis.sum())}/{len(y)} = {y.dis.mean():.1%}" if len(y) else "n/a"
            print(f"  {k:<8} {len(y):>3} ({len(y) / len(x):.1%})   disrupted within 1.5 s: {dr}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
