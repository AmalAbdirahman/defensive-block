#!/usr/bin/env python3
"""Detect step-outs in every match under data/ and write outputs/stepouts.csv plus an attrition summary.

Usage: python scripts/run_stepouts.py [--data-dir data] [--out outputs] [--threshold 4.0] [--forward 2.5]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from defensive_block import backline, io, stepouts


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--out", default="outputs")
    ap.add_argument("--threshold", type=float, default=4.0)
    ap.add_argument("--forward", type=float, default=2.5)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    ids = io.list_matches(args.data_dir)
    if not ids:
        print(f"No matches under {args.data_dir}/matches. Run scripts/download_data.py first.", file=sys.stderr)
        return 1

    tables, attrition = [], []
    for mid in ids:
        t0 = time.time()
        m = io.load_match(mid, args.data_dir)
        bl = backline.back_line(m)
        so = stepouts.step_outs(bl, threshold=args.threshold, forward=args.forward)
        so = stepouts.midfield_detection(so, m)
        tables.append(so)
        rec = dict(match_id=mid, frames=bl.attrs["frames"])
        for a in m.attrition + bl.attrs["attrition"] + so.attrs["attrition"]:
            rec[a["step"]] = dict(before=a["before"], after=a["after"])
        attrition.append(rec)
        print(f"{mid}: frames in scope {bl.attrs['frames']['in_scope']:>6}, step-outs {len(so):>3}, "
              f"core visible {int(so.core_visible.sum()) if len(so) else 0:>3} ({time.time() - t0:.1f} s)")

    so_all = pd.concat(tables, ignore_index=True)
    tag = f"t{args.threshold:g}_f{args.forward:g}"
    so_path = out_dir / ("stepouts.csv" if tag == "t4_f2.5" else f"stepouts_{tag}.csv")
    so_all.to_csv(so_path, index=False)
    (out_dir / (so_path.stem + "_attrition.json")).write_text(json.dumps(attrition, indent=1))

    def total(step, key):
        return sum(r[step][key] for r in attrition if step in r)

    frames_low = sum(r["frames"].get("low_block", 0) for r in attrition)
    frames_med = sum(r["frames"].get("medium_block", 0) for r in attrition)
    core = so_all[so_all.core_visible.astype(bool)]
    print("\n== Summary ==")
    print(f"Frames in block phases: {total('frames_in_block', 'after')}")
    print(f"  ball in defending half: {total('frames_ball_in_half', 'after')}")
    print(f"  >= 4 back-line players: {total('frames_back_line', 'after')} (low {frames_low}, medium {frames_med})")
    print(f"Step-outs, relative depth only: {total('relative_depth_only', 'after')}")
    print(f"Step-outs, with forward rule (before refractory): {total('forward_rule', 'after')}")
    print(f"Step-outs, final: {len(so_all)} (by block {so_all.block.value_counts().to_dict()}, "
          f"by role {so_all.role_group.value_counts().to_dict()})")
    print(f"Stepper visible: {int(so_all.stepper_visible.sum())}")
    print(f"Core visible: {len(core)} (by role {core.role_group.value_counts().to_dict()}, "
          f"by block {core.block.value_counts().to_dict()}, matches {core.match_id.nunique()})")
    print(f"Nearest CM detection share, core sample: mean {core.cm_det.mean():.3f}, "
          f">= 0.85 in {(core.cm_det >= 0.85).mean():.1%}, no CM on pitch {core.cm_id.isna().sum()}")
    print(f"Written {so_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
