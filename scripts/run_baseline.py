#!/usr/bin/env python3
"""No-step-out baseline: step-outs against matched quiet moments of the same back lines.

Reads outputs/stepouts.csv (every detected step-out, used to exclude anchors near them) and outputs/funnel.csv
(core step-outs with disruption and the 5 s outcome). Writes outputs/baseline/{steps,controls,bootstrap_*}.csv and
prints anchors, controls per stratum, empty strata, exploited rates by role, the differences with match-cluster
intervals, and the regression.

Variants: primary (spec section 12, the pre-registered result, written to outputs/baseline/) and past_only
(section 13: no future conditioning, written to outputs/baseline/past_only/ and printed beside the primary).

Usage: python scripts/run_baseline.py [--variant primary|past_only] [--data-dir data] [--n-boot 1000] [--seed 0]
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from defensive_block import backline, baseline as bs, io, outcomes
from defensive_block.backline import REFERENCE_ROLES
from defensive_block.cover import KEY_COLS, TrackIndex

KEY = ["match_id", "player_id", "frame"]
VARIANTS = {
    "primary": dict(anchor_kw={}, max_stepper_rel=None, out="outputs/baseline"),
    "past_only": dict(anchor_kw=dict(after_s=0.0, quiet_roles=REFERENCE_ROLES, exclude="past"), max_stepper_rel=1.5,
                      out="outputs/baseline/past_only"),
}


def build(data_dir: str, stepouts: pd.DataFrame, funnel: pd.DataFrame, anchor_kw: dict | None = None,
          max_stepper_rel: float | None = None) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    steps, ctrls = [], []
    attr = dict(grid=0, in_scope=0, quiet=0, away_from_step_outs=0, control_rows=0, stepper_quiet=0, control_core=0)
    for mid in io.list_matches(data_dir):
        t0 = time.time()
        m = io.load_match(mid, data_dir)
        bl = backline.back_line(m)
        anchors = bs.control_anchors(bl, stepouts[stepouts.match_id == mid], **(anchor_kw or {}))
        for k, v in anchors.attrs["attrition"].items():
            attr[k] += v
        c = bs.control_corridors(anchors, bl)
        attr["control_rows"] += len(c)
        if max_stepper_rel is not None and len(c):
            c = c[c.rel_depth <= max_stepper_rel]
        attr["stepper_quiet"] += len(c)
        c = c[c.core_visible].reset_index(drop=True) if len(c) else c
        attr["control_core"] += len(c)
        if len(c):
            oc = outcomes.outcomes(c[KEY_COLS], TrackIndex(m.tracking), m.events,
                                   pitch_width=m.meta.get("pitch_width", 68.0))
            c = c.merge(oc[KEY + ["outcome", "outcome_reason"]], on=KEY, how="left")
            c["att_poss"] = False
            for team, idx in c.groupby("team_id").groups.items():
                c.loc[idx, "att_poss"] = bs.attacking_in_possession(m.events, team, c.loc[idx, "frame"])
            ctrls.append(c)
        s = funnel[funnel.match_id == mid].copy()
        if len(s):
            s["att_poss"] = [bool(bs.attacking_in_possession(m.events, r.team_id, [r.frame])[0]) for r in s.itertuples()]
            steps.append(s)
        print(f"{mid}: anchors {len(anchors):>4}, core controls {len(c):>5}, step-outs {len(s):>3} ({time.time() - t0:.0f} s)")
    steps = bs.add_strata(pd.concat(steps, ignore_index=True))
    ctrls = bs.add_strata(pd.concat(ctrls, ignore_index=True))
    for d in (steps, ctrls):
        d["exploited"] = d.outcome.eq("exploited")
        d["disrupted"] = d.get("disrupted", False)
    steps["disrupted"] = steps.disrupted.astype(str).str.lower().isin({"true", "1"})
    return steps, ctrls, attr


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-dir", default="data")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="primary")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    v = VARIANTS[args.variant]
    out = Path(v["out"])
    out.mkdir(parents=True, exist_ok=True)

    stepouts = pd.read_csv("outputs/stepouts.csv")
    funnel = pd.read_csv("outputs/funnel.csv")
    print(f"Variant: {args.variant}")
    steps, ctrls, attr = build(args.data_dir, stepouts, funnel, v["anchor_kw"], v["max_stepper_rel"])
    steps.drop(columns=["neighbour_ids"], errors="ignore").to_csv(out / "steps.csv", index=False)
    ctrls.drop(columns=["neighbour_ids"], errors="ignore").to_csv(out / "controls.csv", index=False)

    pd.set_option("display.width", 200)
    print("\n== Anchors ==")
    print(f"grid frames (every 2.0 s) {attr['grid']} -> in scope {attr['in_scope']} -> quiet {attr['quiet']} -> "
          f"away from step-outs {attr['away_from_step_outs']} anchors")
    print(f"control rows (anchor x back-line player) {attr['control_rows']} -> stepper rel_depth filter "
          f"{attr['stepper_quiet']} -> core visible {attr['control_core']}")

    keys = ["grp"] + bs.STRATA
    print("\n== Controls and step-outs per stratum (core) ==")
    tab = pd.concat([ctrls.groupby(keys).size().rename("controls"),
                     ctrls.groupby(keys).exploited.mean().rename("ctrl_exploited"),
                     steps.groupby(keys).size().rename("step_outs"),
                     steps[~steps.disrupted].groupby(keys).size().rename("step_outs_nondisrupted")], axis=1).fillna(0)
    print(tab.round(3).to_string())
    empty = tab[(tab.step_outs > 0) & (tab.controls == 0)]
    print("Step-out strata with no controls:", empty.index.tolist() or "none")
    print("Controls with missing strata (dropped):", int(ctrls[keys].isna().any(axis=1).sum()))

    for name, s in [("unconditional (all core step-outs)", steps), ("conditional (non-disrupted)", steps[~steps.disrupted])]:
        boot = bs.bootstrap(s, ctrls, n=args.n_boot, seed=args.seed,
                            stat_fn=(bs.stat if s is steps else (lambda d: bs.stat(d, with_logit=False))))
        tag = "unconditional" if s is steps else "conditional"
        boot.to_csv(out / f"bootstrap_{tag}.csv", index=False)
        print(f"\n== {name}: {args.n_boot} match resamples, seed {args.seed} ==")
        print(boot.round(4).to_string(index=False))

    prim = Path(VARIANTS["primary"]["out"])
    if args.variant != "primary" and (prim / "bootstrap_unconditional.csv").exists():
        print("\n== Side by side: primary (section 12) vs past-only (section 13) ==")
        for tag in ("unconditional", "conditional"):
            a = pd.read_csv(prim / f"bootstrap_{tag}.csv").set_index("stat")
            b = pd.read_csv(out / f"bootstrap_{tag}.csv").set_index("stat")
            fmt = lambda r: f"{r.estimate:+.4f} [{r.lo:+.4f}, {r.hi:+.4f}]"
            print(f"-- {tag}")
            for k in a.index:
                if k in b.index:
                    print(f"  {k:<22} primary {fmt(a.loc[k]):<34} past-only {fmt(b.loc[k])}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
