#!/usr/bin/env python3
"""Sample 50 core-visible step-outs (25 CB, 25 FB+WB, fixed seed), render a GIF per clip and write the labelling CSV.

Reads outputs/stepouts.csv (from scripts/run_stepouts.py). Writes labels/clips/<clip_id>.gif (gitignored) and
labels/stepouts_to_label.csv (round 1) or labels/stepouts_to_label_r<N>.csv, with an empty is_real column.
Round N > 1 excludes every step-out sampled in earlier rounds (so a second round draws 50 new clips).

Label each clip in is_real: 1 = a genuine step-out (the player leaves the line on his own, forward, at about
t = 0), 0 = not (left behind by a dropping line, tracking artefact, not a back-line action). Add notes freely.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from defensive_block import io, viz

SEED = 20261212
PER_STRATUM = 25


def label_path(labels_dir: Path, rnd: int) -> Path:
    return labels_dir / ("stepouts_to_label.csv" if rnd == 1 else f"stepouts_to_label_r{rnd}.csv")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stepouts", default="outputs/stepouts.csv")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--round", type=int, default=1, dest="rnd")
    ap.add_argument("--no-render", action="store_true", help="write the CSV only")
    ap.add_argument("--force", action="store_true", help="overwrite an existing labelling CSV")
    args = ap.parse_args()

    labels_dir = Path(args.labels_dir)
    out_csv = label_path(labels_dir, args.rnd)
    if out_csv.exists() and not args.force:
        print(f"{out_csv} exists; refusing to overwrite labels (use --force).", file=sys.stderr)
        return 1

    so = pd.read_csv(args.stepouts)
    pool = so[so.core_visible.astype(bool)].copy()
    pool["stratum"] = np.where(pool.role_group == "CB", "CB", "FB+WB")
    n_pool = len(pool)
    for r in range(1, args.rnd):
        prev = pd.read_csv(label_path(labels_dir, r))
        key = ["match_id", "player_id", "frame"]
        pool = pool.merge(prev[key], on=key, how="left", indicator=True)
        pool = pool[pool._merge == "left_only"].drop(columns="_merge")
    print(f"Core-visible pool: {n_pool}; after excluding earlier rounds: {len(pool)}")

    rng = np.random.default_rng(SEED + args.rnd - 1)
    parts = []
    for stratum, g in pool.groupby("stratum"):
        if len(g) < PER_STRATUM:
            print(f"Only {len(g)} step-outs in stratum {stratum}; need {PER_STRATUM}.", file=sys.stderr)
            return 1
        parts.append(g.iloc[rng.choice(len(g), PER_STRATUM, replace=False)])
    sample = pd.concat(parts)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    prefix = "S" if args.rnd == 1 else f"S{args.rnd}_"
    sample.insert(0, "clip_id", [f"{prefix}{i + 1:02d}" for i in range(len(sample))])
    sample["clip"] = [f"clips/{c}.gif" for c in sample.clip_id]

    if not args.no_render:
        for mid, g in sample.groupby("match_id"):
            m = io.load_match(mid, args.data_dir)
            for r in g.to_dict("records"):
                viz.animate_step_out(m, r, labels_dir / r["clip"], title=f"{r['clip_id']}   {r['role']}   {r['block']}")
                print(f"rendered {r['clip_id']}")

    sheet = sample[["clip_id", "clip", "match_id", "period", "frame", "team_id", "player_id", "role", "role_group",
                    "block"]].copy()
    sheet["is_real"] = ""
    sheet["notes"] = ""
    labels_dir.mkdir(parents=True, exist_ok=True)
    sheet.to_csv(out_csv, index=False)
    print(f"Wrote {out_csv}: {sheet.role_group.value_counts().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
