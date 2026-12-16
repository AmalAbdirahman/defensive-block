#!/usr/bin/env python3
"""Render the README figures from the funnel and robustness outputs (no new analysis).

  figures/fig1_candidates/<match>_<player>_<frame>.png   Figure 1 candidates (pick one, copy to figures/fig1_step_out.png)
  figures/fig2_role_funnel.png                           Figure 2

Needs outputs/funnel.csv (scripts/run_cover.py), outputs/stepout_type.csv (scripts/run_stepout_type.py)
and outputs/robustness/bootstrap.csv (scripts/run_robustness.py).
Usage: python scripts/make_figures.py [--data-dir data] [--pick MATCH:PLAYER:FRAME]
"""
from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

import pandas as pd

from defensive_block import figures, io

CANDIDATES = [(2015213, 23883, 55708), (2006229, 9520, 32963), (1899585, 51667, 46494)]
NOTE = ("Core-visible step-outs in medium and low blocks, 20 A-League matches. Bars and error bars: estimate and "
        "match-cluster bootstrap 95% interval (1,000 resamples).\nCB disruption is 0/50, so its bootstrap interval is "
        "degenerate; the dashed tick is the Wilson 95% upper bound. The CB minus FB/WB gap in exploitation holds in "
        "low and medium blocks.")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="figures")
    ap.add_argument("--pick", help="MATCH:PLAYER:FRAME of the chosen Figure 1 candidate")
    args = ap.parse_args()
    out = Path(args.out)
    (out / "fig1_candidates").mkdir(parents=True, exist_ok=True)
    funnel = pd.read_csv("outputs/funnel.csv")
    boot = pd.read_csv("outputs/robustness/bootstrap.csv")

    res = figures.funnel_results(funnel, boot, note=NOTE)
    print("Figure 2:", figures.figure_funnel(res, out / "fig2_role_funnel.png"))

    key_cols = ["match_id", "player_id", "frame"]
    types = pd.read_csv("outputs/stepout_type.csv")[key_cols + ["type"]]  # scripts/run_stepout_type.py
    rows = funnel.merge(types, on=key_cols, how="left").set_index(key_cols)
    for key in CANDIDATES:
        if key not in rows.index:
            print(f"candidate {key} not in outputs/funnel.csv", file=sys.stderr)
            return 1
        r = rows.loc[key]
        so = dict(r, match_id=key[0], player_id=key[1], frame=key[2])
        m = io.load_match(key[0], args.data_dir)
        p = figures.figure_step_out(m, so, out / "fig1_candidates" / f"{key[0]}_{key[1]}_{key[2]}.png",
                                    outcome_frame=r.outcome_frame, outcome_reason=r.outcome_reason)
        print("Figure 1 candidate:", p)
    if args.pick:
        key = "_".join(args.pick.split(":"))
        shutil.copy(out / "fig1_candidates" / f"{key}.png", out / "fig1_step_out.png")
        print("Figure 1:", out / "fig1_step_out.png")
    return 0


if __name__ == "__main__":
    sys.exit(main())
