#!/usr/bin/env python3
"""Sample 50 blind cover clips (25 CB, 25 FB+WB) from the stage 2 step-outs and fix the calibration / test split.

Reads outputs/funnel.csv (scripts/run_cover.py) and uses only the disruption flag and the frozen corridor geometry;
sampling never looks at the response. Disrupted step-outs are excluded. Within each stratum, 10 clips go to
`calibration` and 15 to `test`, with a fixed seed, before anyone labels.

Writes:
  labels/clips/cover/<clip_id>.gif   (gitignored) pitch animation, t - 2 s to t + 3 s, corridor shaded
  labels/cover_to_label.csv          the labelling sheet: fill `label` with covered, uncovered or unclear
  labels/cover_split.csv             clip_id -> calibration | test (kept out of the sheet)

Labelling rule: watch the shaded corridor the stepper leaves. `covered` if, by the moment the threat arrives
(or 3 s after the step-out, whichever is first), a team-mate has closed it: the neighbours squeeze the gap or
someone drops into it. `uncovered` if the space stays open. `unclear` if you cannot tell from the animation.
Do not open outputs/funnel.csv before labelling: it holds the model's response.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from defensive_block import io, viz

SEED = 20261213
PER_STRATUM = 25
N_CALIBRATION = 10


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--funnel", default="outputs/funnel.csv")
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--no-render", action="store_true", help="write the CSVs only")
    ap.add_argument("--force", action="store_true", help="overwrite an existing labelling sheet")
    args = ap.parse_args()

    labels_dir = Path(args.labels_dir)
    sheet_path = labels_dir / "cover_to_label.csv"
    split_path = labels_dir / "cover_split.csv"
    if sheet_path.exists() and not args.force:
        print(f"{sheet_path} exists; refusing to overwrite labels (use --force).", file=sys.stderr)
        return 1

    geo = ["match_id", "team_id", "player_id", "role", "role_group", "period", "frame", "block", "attack_dir",
           "x", "y", "disrupted", "y_lo", "y_hi", "u_max"]
    f = pd.read_csv(args.funnel, usecols=geo)
    pool = f[~f.disrupted.astype(bool)].copy()
    pool["stratum"] = np.where(pool.role_group == "CB", "CB", "FB+WB")
    print(f"Stage 2 pool (core visible, not disrupted): {len(pool)} {pool.stratum.value_counts().to_dict()}")

    rng = np.random.default_rng(SEED)
    parts = []
    for stratum, g in pool.sort_values(["match_id", "frame", "player_id"]).groupby("stratum"):
        if len(g) < PER_STRATUM:
            print(f"Only {len(g)} step-outs in stratum {stratum}; need {PER_STRATUM}.", file=sys.stderr)
            return 1
        pick = g.iloc[rng.choice(len(g), PER_STRATUM, replace=False)].copy()
        pick["split"] = ["calibration"] * N_CALIBRATION + ["test"] * (PER_STRATUM - N_CALIBRATION)
        parts.append(pick)
    sample = pd.concat(parts)
    sample = sample.iloc[rng.permutation(len(sample))].reset_index(drop=True)
    sample.insert(0, "clip_id", [f"C{i + 1:02d}" for i in range(len(sample))])
    sample["clip"] = [f"clips/cover/{c}.gif" for c in sample.clip_id]

    if not args.no_render:
        for mid, g in sample.groupby("match_id"):
            m = io.load_match(mid, args.data_dir)
            for r in g.to_dict("records"):
                viz.animate_step_out(m, r, labels_dir / r["clip"], title=f"{r['clip_id']}   {r['role']}   {r['block']}",
                                     corridor=dict(y_lo=r["y_lo"], y_hi=r["y_hi"], u_max=r["u_max"]))
                print(f"rendered {r['clip_id']}")

    labels_dir.mkdir(parents=True, exist_ok=True)
    sheet = sample[["clip_id", "clip", "match_id", "period", "frame", "team_id", "player_id", "role", "role_group",
                    "block"]].copy()
    sheet["label"] = ""
    sheet["notes"] = ""
    sheet.to_csv(sheet_path, index=False)
    sample[["clip_id", "split"]].to_csv(split_path, index=False)
    print(f"Wrote {sheet_path} and {split_path}: "
          f"{sample.groupby(['stratum', 'split']).size().to_dict()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
