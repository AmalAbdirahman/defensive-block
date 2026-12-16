#!/usr/bin/env python3
"""Funnel on the core-visible step-outs: disruption (stage 1), then cover response and the 5 s outcome (stage 2).

Reads outputs/stepouts.csv (scripts/run_stepouts.py). Thresholds come from labels/thresholds.json when it exists,
otherwise the provisional defaults in defensive_block.cover. Writes outputs/funnel.csv (one row per core-visible
step-out: disruption, outcome, and for stage 2 rows the cover columns) and prints the summary.

Usage: python scripts/run_cover.py [--data-dir data] [--stepouts outputs/stepouts.csv] [--out outputs]
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import pandas as pd

from defensive_block import cover, io, outcomes

KEY = ["match_id", "player_id", "frame"]


def thresholds(path: Path) -> tuple[float, float, str]:
    if path.exists():
        t = json.loads(path.read_text())
        return float(t["w_cb"]), float(t["w_fb"]), f"{path} (calibrated)"
    return cover.DEFAULT_W_CB, cover.DEFAULT_W_FB, "provisional defaults (not calibrated)"


def run(stepouts: pd.DataFrame, data_dir: str, w_cb: float, w_fb: float, verbose: bool = True) -> pd.DataFrame:
    core = stepouts[stepouts.core_visible.astype(bool)]
    parts = []
    for mid, so in core.groupby("match_id"):
        t0 = time.time()
        m = io.load_match(mid, data_dir)
        so = so.reset_index(drop=True)
        st1 = outcomes.disruption(so, m.events)
        idx = cover.TrackIndex(m.tracking)
        pw = m.meta.get("pitch_width", cover.PITCH_WIDTH)
        cv = cover.cover(so, idx, m.events, w_cb=w_cb, w_fb=w_fb, pitch_width=pw)
        oc = outcomes.outcomes(so, idx, m.events, pitch_width=pw)
        cv_cols = [c for c in cv.columns if c not in so.columns or c in KEY]
        out = (st1.merge(oc[KEY + ["outcome", "outcome_frame", "outcome_reason"]], on=KEY, how="left")
                  .merge(cv[cv_cols], on=KEY, how="left"))
        out["stage2"] = ~out.disrupted
        parts.append(out)
        if verbose:
            print(f"{mid}: core {len(so):>3}, disrupted {int(st1.disrupted.sum()):>2}, "
                  f"covered {int((cv.response == 'covered').sum()):>2}/{len(cv):>2} ({time.time() - t0:.1f} s)")
    return pd.concat(parts, ignore_index=True)


def summary(f: pd.DataFrame) -> None:
    n = len(f)
    d = int(f.disrupted.sum())
    print(f"\n== Funnel stage 1: disruption ==\nOverall {d}/{n} = {d / n:.1%}")
    for g, x in f.groupby("role_group"):
        print(f"  {g}: {int(x.disrupted.sum())}/{len(x)} = {x.disrupted.mean():.1%}")
    print("  by type:", f[f.disrupted].disruption_type.value_counts().to_dict())

    s2 = f[f.stage2]
    print(f"\n== Funnel stage 2: response (n = {len(s2)}) ==")
    print(pd.crosstab(s2.role_group, s2.response, margins=True).to_string())
    print(pd.crosstab(s2.block, s2.response, margins=True).to_string())
    occ = s2.occupied.astype(str).str.lower().isin({"true", "1"})
    print(f"occupied == True: {int(occ.sum())} (of which also narrow: {int((occ & s2.narrow.astype(str).str.lower().isin({'true', '1'})).sum())});"
          " cover_by records width first, so cover_by == 'occupied' counts only occupied-and-not-narrow rows")
    print("cover_by:", s2.cover_by.value_counts(dropna=False).to_dict())
    print("covering roles (occupied):", s2[s2.occupied.astype(bool)].cover_role.value_counts().to_dict())
    print("clock stop reasons:", s2.stop_reason.value_counts().to_dict())

    print("\n== Outcome by response (stage 2) ==")
    print(pd.crosstab(s2.response, s2.outcome, margins=True).to_string())
    print("outcome reasons:", s2.outcome_reason.value_counts(dropna=False).to_dict())
    print("Disrupted rows, outcome:", f[f.disrupted].outcome.value_counts().to_dict())

    print("\n== Clock length (s) ==")
    for resp, x in s2.groupby("response"):
        short = (x.clock_s <= 0.6).mean()
        print(f"  {resp}: median {x.clock_s.median():.1f}, n {len(x)}, stopped within 0.6 s {short:.1%}")
    unc = s2[s2.response == "uncovered"]
    if len(unc) and (unc.clock_s <= 0.6).mean() > 0.5:
        print("  FLAG: most uncovered cases stop within 0.6 s")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--stepouts", default="outputs/stepouts.csv")
    ap.add_argument("--thresholds", default="labels/thresholds.json")
    ap.add_argument("--out", default="outputs")
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)

    so = pd.read_csv(args.stepouts)
    if "attack_dir" not in so:
        print("stepouts.csv has no attack_dir column: re-run scripts/run_stepouts.py.", file=sys.stderr)
        return 1
    w_cb, w_fb, src = thresholds(Path(args.thresholds))
    print(f"w_cb = {w_cb:g} m, w_fb = {w_fb:g} m from {src}")
    f = run(so, args.data_dir, w_cb, w_fb)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    out = Path(args.out) / "funnel.csv"
    f.to_csv(out, index=False)
    summary(f)
    print(f"\nWritten {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
