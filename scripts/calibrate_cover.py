#!/usr/bin/env python3
"""Calibrate w_cb and w_fb on the 20 calibration clips, then report agreement on the 30 test clips.

  python scripts/calibrate_cover.py calibrate   # calibration labels only -> labels/thresholds.json (refuses to overwrite)
  python scripts/calibrate_cover.py evaluate    # frozen thresholds -> confusion matrices on the test clips, by branch

Inputs: labels/cover_to_label.csv (label: covered, uncovered, unclear), labels/cover_split.csv, and the model's
measurements in outputs/funnel.csv (width_m at the clock stop, occupied). The model says covered when
occupied or width_m < w. `unclear` labels are excluded from tuning and scoring and counted.

Calibration picks, per branch, the w that maximises agreement on the calibration clips; when a range of w ties,
it takes the middle of the widest tied interval between neighbouring observed widths.

The 50 clips were drawn from the v1.3 detector's sample. 13 of them (5 calibration, 8 test) are not v1.4 step-outs
(no detected start), so they are absent from the current outputs/funnel.csv: they are listed and skipped, and
evaluate scores the clips that remain (on v1.4: 16 of 21 test clips agree, against 21 of 29 on all 30 v1.3 clips).
The frozen thresholds in labels/thresholds.json are not recomputed.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

KEY = ["match_id", "player_id", "frame"]
LABELS = {"covered", "uncovered", "unclear"}
W_NAME = {"CB": "w_cb", "FB": "w_fb"}


def load(labels_dir: Path, funnel: Path) -> pd.DataFrame:
    sheet = pd.read_csv(labels_dir / "cover_to_label.csv", dtype={"label": str})
    split = pd.read_csv(labels_dir / "cover_split.csv")
    f = pd.read_csv(funnel, usecols=KEY + ["branch", "width_m", "occupied", "clock_s", "stop_reason", "cover_role"])
    df = sheet.merge(split, on="clip_id").merge(f, on=KEY, how="left")
    missing = df[df.branch.isna()]
    if len(missing):
        print(f"WARNING: {len(missing)} clips not in {funnel} (v1.3 step-outs without a detected start), skipped: "
              f"{missing.clip_id.tolist()} ({missing.split.value_counts().to_dict()})")
        df = df[df.branch.notna()].copy()
    df["label"] = df.label.fillna("").str.strip().str.lower()
    bad = sorted(set(df.label) - LABELS - {""})
    if bad:
        raise SystemExit(f"unrecognised labels {bad}; use covered, uncovered or unclear")
    df["occupied"] = df.occupied.astype(str).str.lower().isin({"true", "1"})
    return df


def predict(df: pd.DataFrame, w: float) -> pd.Series:
    return np.where(df.occupied | (df.width_m < w), "covered", "uncovered")


def best_w(g: pd.DataFrame) -> tuple[float, int, list[float]]:
    """w maximising agreement; returns (w, correct, tied interval [lo, hi])."""
    xs = np.sort(g.width_m.dropna().unique())
    edges = np.concatenate([[0.0], xs, [xs.max() + 10.0 if len(xs) else 50.0]])
    # Agreement is constant between consecutive observed widths; score each open interval by its midpoint.
    best, cands = -1, []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if hi <= lo:
            continue
        k = int((predict(g, (lo + hi) / 2) == g.label).sum())
        if k > best:
            best, cands = k, [(lo, hi)]
        elif k == best:
            cands.append((lo, hi))
    lo, hi = max(cands, key=lambda c: c[1] - c[0])
    return round((lo + hi) / 2, 2), best, [float(lo), float(hi)]


def confusion(g: pd.DataFrame, w: float) -> pd.DataFrame:
    pred = pd.Series(predict(g, w), index=g.index, name="model")
    return pd.crosstab(g.label.rename("label"), pred).reindex(index=["covered", "uncovered"],
                                                               columns=["covered", "uncovered"], fill_value=0)


def calibrate(df: pd.DataFrame, out: Path) -> int:
    if out.exists():
        print(f"{out} exists: thresholds are frozen. Delete it deliberately to recalibrate.", file=sys.stderr)
        return 1
    cal = df[df.split == "calibration"]
    if (cal.label == "").any():
        print(f"{int((cal.label == '').sum())} calibration clips unlabelled: {cal[cal.label == ''].clip_id.tolist()}",
              file=sys.stderr)
        return 1
    res = dict(source="calibration split of labels/cover_to_label.csv", branches={})
    for br, g in cal.groupby("branch"):
        used = g[g.label != "unclear"]
        w, k, interval = best_w(used)
        res[W_NAME[br]] = w
        res["branches"][br] = dict(n_clips=len(g), n_unclear=int((g.label == "unclear").sum()), n_used=len(used),
                                   correct=k, agreement=round(k / len(used), 3) if len(used) else None,
                                   tied_interval_m=interval, clip_ids=sorted(used.clip_id))
        print(f"{br}: {W_NAME[br]} = {w} m, {k}/{len(used)} agree on calibration (unclear {int((g.label == 'unclear').sum())}),"
              f" tied interval {interval[0]:.1f} to {interval[1]:.1f} m")
        print(confusion(used, w).to_string(), "\n")
    out.write_text(json.dumps(res, indent=1))
    print(f"Frozen in {out}")
    return 0


def evaluate(df: pd.DataFrame, thr_path: Path) -> int:
    if not thr_path.exists():
        print(f"No {thr_path}: run calibrate first.", file=sys.stderr)
        return 1
    thr = json.loads(thr_path.read_text())
    test = df[df.split == "test"]
    if (test.label == "").any():
        print(f"WARNING: {int((test.label == '').sum())} test clips unlabelled; scoring the rest.")
    test = test[test.label != ""]
    for br, g in test.groupby("branch"):
        w = thr[W_NAME[br]]
        used = g[g.label != "unclear"]
        cm = confusion(used, w)
        k = int(np.trace(cm.to_numpy()))
        print(f"== {br} branch, {W_NAME[br]} = {w} m: agreement {k}/{len(used)}"
              f" ({k / len(used):.0%}), unclear excluded {int((g.label == 'unclear').sum())} ==")
        print(cm.to_string())
        dis = used.assign(model=predict(used, w))
        dis = dis[dis.model != dis.label]
        if len(dis):
            print("Disagreements:")
            print(dis[["clip_id", "role", "block", "label", "model", "width_m", "occupied", "cover_role", "clock_s",
                       "stop_reason", "notes"]].to_string(index=False))
        print()
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["calibrate", "evaluate"])
    ap.add_argument("--labels-dir", default="labels")
    ap.add_argument("--funnel", default="outputs/funnel.csv")
    args = ap.parse_args()
    labels_dir = Path(args.labels_dir)
    df = load(labels_dir, Path(args.funnel))
    thr = labels_dir / "thresholds.json"
    return calibrate(df, thr) if args.command == "calibrate" else evaluate(df, thr)


if __name__ == "__main__":
    sys.exit(main())
