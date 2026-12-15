#!/usr/bin/env python3
"""Step-out precision from the labelling CSV, overall and by role, with Wilson 95% intervals.

Usage: python scripts/score_labels.py [labels_csv] [--column is_real]
  e.g. python scripts/score_labels.py labels/stepouts_to_label.csv --column is_real
Pass mark: precision >= 80% on the 50 labels. Recall is not measured.
"""
from __future__ import annotations

import math
import sys

import pandas as pd

PASS_MARK = 0.80
TRUE = {"1", "y", "yes", "true", "real"}
FALSE = {"0", "n", "no", "false", "not"}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return float("nan"), float("nan")
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("path", nargs="?", default="labels/stepouts_to_label.csv")
    ap.add_argument("--column", default="is_real")
    ap.add_argument("--sheet", default="labels/stepouts_to_label.csv", help="sheet with role_group, joined on clip_id")
    args = ap.parse_args()
    path = args.path
    df = pd.read_csv(path, dtype={args.column: str})
    if "role_group" not in df.columns:
        df = df.merge(pd.read_csv(args.sheet)[["clip_id", "role_group"]], on="clip_id", how="left")
    lab = df[args.column].fillna("").str.strip().str.lower()
    unknown = sorted(set(lab) - TRUE - FALSE - {""})
    if unknown:
        print(f"Unrecognised is_real values: {unknown}", file=sys.stderr)
        return 1
    df = df.assign(real=lab.isin(TRUE), labelled=lab != "")
    missing = int((~df.labelled).sum())
    if missing:
        print(f"WARNING: {missing} clips not labelled; scoring the {int(df.labelled.sum())} that are.")
    df = df[df.labelled]
    if df.empty:
        print(f"No labels in {path}: fill is_real with 1 (real) or 0 (not) and save as CSV.", file=sys.stderr)
        return 1

    def line(name, g):
        k, n = int(g.real.sum()), len(g)
        lo, hi = wilson(k, n)
        print(f"{name:<8} precision {k}/{n} = {k / n:.1%}  (95% CI {lo:.1%} to {hi:.1%})")

    line("overall", df)
    for grp in ("CB", "FB", "WB"):
        g = df[df.role_group == grp]
        if len(g):
            line(grp, g)
    g = df[df.role_group.isin(["FB", "WB"])]
    if len(g):
        line("FB+WB", g)
    prec = df.real.mean()
    print(f"\nPass mark: precision >= {PASS_MARK:.0%} on {len(df)} labels: {'PASS' if prec >= PASS_MARK else 'FAIL'}")
    print("Recall is not measured.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
