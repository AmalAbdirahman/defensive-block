#!/usr/bin/env python3
"""Robustness of the role funnel: threshold grid, camera subsets, match-cluster
bootstrap and leave-one-team-out for the role funnel (CB against FB/WB; low against medium block).

Writes outputs/robustness/{grid,camera,bootstrap,loto,rows,exposure}.csv and prints every table.

Usage: python scripts/run_robustness.py [--data-dir data] [--out outputs/robustness] [--n-boot 1000] [--seed 0]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from defensive_block import io, robustness as rb

HEAD = ["disruption_CB", "disruption_FB/WB", "disruption_gap_CB_minus_FBWB",
        "exploited_CB", "exploited_FB/WB", "exploited_gap_CB_minus_FBWB"]


def stats(df: pd.DataFrame) -> dict:
    bd = rb.logistic_ball_depth(df)  # spec section 15
    return {**rb.role_funnel_stats(df), **{f"logit_{k}": v for k, v in rb.logistic(df).items()},
            **{f"logit_bd_{k}": v for k, v in bd.items()}, "or_bd_CB": float(np.exp(bd["CB"]))}


def direction(df: pd.DataFrame) -> pd.Series:
    """Headline directions: CB disrupt less than FB/WB, and are exploited more."""
    return pd.Series(dict(disruption_CB_lower=bool(df.disruption_gap_CB_minus_FBWB.lt(0).all()),
                          exploited_CB_higher=bool(df.exploited_gap_CB_minus_FBWB.gt(0).all())))


def run(data_dir: str, out: Path, n_boot: int, seed: int) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    ids = io.list_matches(data_dir)
    t0 = time.time()
    v13 = dict(label="v1.3_t4_f2.5", threshold=4.0, forward=2.5, baseline_detected=False)
    grid = rb.threshold_grid(ids, data_dir=data_dir, extra=[v13])
    rows, expo = grid.attrs["rows"], grid.attrs["exposure"]
    print(f"Grid and funnel on {len(ids)} matches: {time.time() - t0:.0f} s")

    main = rows[rows.config == "t4_f2.5"]
    core = main[rb._as_bool(main.core_visible)]
    v13core = rows[(rows.config == v13["label"]) & rb._as_bool(rows.core_visible)]
    camera = pd.DataFrame([
        dict(sample="core visible (v1.4)", **rb.cell_summary(core)),
        dict(sample="stepper visible (v1.4)", **rb.cell_summary(main[rb._as_bool(main.stepper_visible)])),
        dict(sample="all step-outs (v1.4)", **rb.cell_summary(main)),
        dict(sample="core visible, no baseline detection (v1.3)", **rb.cell_summary(v13core)),
    ])

    boot = rb.match_cluster_bootstrap(core, stats, n=n_boot, seed=seed)
    loto = rb.leave_one_team_out(core, rb.role_funnel_stats)

    g = grid[grid.config != v13["label"]]
    tables = dict(grid=grid, camera=camera, bootstrap=boot, loto=loto,
                  rows=rows.drop(columns=["neighbour_ids"], errors="ignore"), exposure=expo)
    for k, v in tables.items():
        v.to_csv(out / f"{k}.csv", index=False)

    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 40)
    fmt = lambda d, cols: d[cols].round(3).to_string(index=False)
    print("\n== 1. Threshold grid (core visible, v1.4) ==")
    print(fmt(grid, ["config", "n_all", "n", "n_CB", "n_FBWB", "per_player_hour_CB", "per_player_hour_FBWB"] + HEAD))
    print("Directions across the 9 cells:", direction(g).to_dict())
    print("\n== 2. Camera subsets (t 4.0, f 2.5) ==")
    print(fmt(camera, ["sample", "n", "n_CB", "n_FBWB"] + HEAD))
    print("Directions across the 4 samples:", direction(camera).to_dict())
    print(f"\n== 3. Match-cluster bootstrap, core v1.4 (n = {len(core)}, {core.match_id.nunique()} matches, "
          f"{n_boot} resamples, seed {seed}) ==")
    print(boot.round(3).to_string(index=False))
    o = boot.set_index("stat").loc["or_bd_CB"]
    print(f"CB odds ratio, block and ball depth controlled (spec 15): {o.estimate:.2f} ({o.lo:.2f} to {o.hi:.2f}); "
          f"failed or separated resamples: {n_boot - int(o.n_valid)}")
    print("\n== 4. Leave-one-team-out (team's step-outs as defender removed) ==")
    print(fmt(loto, ["team_left_out", "n_removed"] + HEAD))
    for c in ["disruption_gap_CB_minus_FBWB", "exploited_gap_CB_minus_FBWB"]:
        print(f"  {c}: range {loto[c].min():.3f} to {loto[c].max():.3f}")
    print("Directions across all teams:", direction(loto).to_dict())
    flips = loto[(loto.disruption_gap_CB_minus_FBWB >= 0) | (loto.exploited_gap_CB_minus_FBWB <= 0)]
    print("Teams whose removal changes a direction:", flips.team_left_out.tolist() or "none")
    return tables


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="outputs/robustness")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    if not io.list_matches(args.data_dir):
        print(f"No matches under {args.data_dir}/matches. Run scripts/download_data.py first.", file=sys.stderr)
        return 1
    run(args.data_dir, Path(args.out), args.n_boot, args.seed)
    return 0


if __name__ == "__main__":
    sys.exit(main())
