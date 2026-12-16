"""Robustness: threshold grid, camera subsets, match-cluster bootstrap, leave-one-team-out.

The headline is the role funnel: for CB against FB/WB (and low against medium block), the 1.5 s disruption rate
and the 5 s exploited rate among non-disrupted step-outs. Cover is exploratory and is not used here.
"""
from __future__ import annotations

import logging
from typing import Callable, Iterable

import numpy as np
import pandas as pd

from . import backline, io, outcomes, stepouts
from .cover import TrackIndex

log = logging.getLogger(__name__)

FUNNEL_COLS = ["disrupted", "disruption_type", "outcome", "outcome_reason"]


def _as_bool(s: pd.Series) -> pd.Series:
    return s.astype(str).str.strip().str.lower().isin({"true", "1", "1.0"})


# ---------------------------------------------------------------- pipeline


def exposure(bl: pd.DataFrame) -> pd.DataFrame:
    """In-scope player-frames by role group and block (the denominator of step-out rates)."""
    x = bl[bl.in_scope]
    return x.groupby(["role_group", "block"]).size().rename("player_frames").reset_index()


def funnel_rows(match: io.Match, so: pd.DataFrame, track: TrackIndex | None = None) -> pd.DataFrame:
    """Step-outs plus disruption (1.5 s) and the independent 5 s outcome. Rows are not filtered."""
    if so.empty:
        return so.assign(**{c: pd.Series(dtype=object) for c in FUNNEL_COLS})
    so = so.reset_index(drop=True)
    st1 = outcomes.disruption(so, match.events)
    oc = outcomes.outcomes(so, track if track is not None else TrackIndex(match.tracking), match.events,
                           pitch_width=match.meta.get("pitch_width", 68.0))
    key = ["match_id", "player_id", "frame"]
    return st1.merge(oc[key + ["outcome", "outcome_frame", "outcome_reason"]], on=key, how="left")


def threshold_grid(match_ids: Iterable, thresholds=(3.5, 4.0, 5.0), forwards=(2.0, 2.5, 3.0), data_dir="data",
                   loader: Callable | None = None, baseline_detected: bool = True,
                   extra: Iterable[dict] = ()) -> pd.DataFrame:
    """Run detection and the funnel for every (threshold, forward) cell, plus any extra configurations
    (dicts with threshold, forward, baseline_detected and a label). Returns one summary row per configuration
    (see cell_summary); attrs["rows"] holds every step-out with funnel columns and attrs["exposure"] the
    in-scope player-frames per match.
    """
    loader = loader or io.load_match
    configs = [dict(label=f"t{t:g}_f{f:g}", threshold=t, forward=f, baseline_detected=baseline_detected)
               for t in thresholds for f in forwards] + list(extra)
    rows, expo = [], []
    for mid in match_ids:
        m = loader(mid, data_dir)
        bl = backline.back_line(m)
        e = exposure(bl)
        expo.append(e.assign(match_id=m.match_id))
        track = TrackIndex(m.tracking)
        for c in configs:
            so = stepouts.step_outs(bl, threshold=c["threshold"], forward=c["forward"],
                                    baseline_detected=c["baseline_detected"])
            fr = funnel_rows(m, so, track)
            rows.append(fr.assign(config=c["label"], threshold=c["threshold"], forward=c["forward"],
                                  baseline_detected=c["baseline_detected"]))
        log.info("threshold_grid: match %s done", mid)
    allrows = pd.concat(rows, ignore_index=True)
    ex = pd.concat(expo, ignore_index=True)
    summ = []
    for c in configs:
        r = allrows[allrows.config == c["label"]]
        core = r[_as_bool(r.core_visible)] if len(r) else r
        summ.append(dict(config=c["label"], threshold=c["threshold"], forward=c["forward"],
                         baseline_detected=c["baseline_detected"], n_all=len(r), **cell_summary(core, ex)))
    out = pd.DataFrame(summ)
    out.attrs["rows"] = allrows
    out.attrs["exposure"] = ex
    return out


# ---------------------------------------------------------------- statistics


def _group(df: pd.DataFrame) -> pd.Series:
    return df.role_group.where(df.role_group == "CB", "FB/WB")


def role_funnel_stats(df: pd.DataFrame) -> dict:
    """Disruption rate (all step-outs) and exploited rate (non-disrupted step-outs) for CB, FB/WB, low and
    medium block, and the CB minus FB/WB gaps. NaN where a group is empty."""
    d = df.assign(grp=_group(df), dis=_as_bool(df.disrupted), exp=df.outcome.eq("exploited"))
    out = {}
    groups = {"CB": d.grp == "CB", "FB/WB": d.grp == "FB/WB",
              "low": d.block == "low_block", "medium": d.block == "medium_block", "pooled": d.grp.notna()}
    for name, mask in groups.items():
        g = d[mask]
        s2 = g[~g.dis]
        out[f"n_{name}"] = len(g)
        out[f"disruption_{name}"] = g.dis.mean() if len(g) else np.nan
        out[f"exploited_{name}"] = s2.exp.mean() if len(s2) else np.nan
    out["disruption_gap_CB_minus_FBWB"] = out["disruption_CB"] - out["disruption_FB/WB"]
    out["exploited_gap_CB_minus_FBWB"] = out["exploited_CB"] - out["exploited_FB/WB"]
    return out


def cell_summary(core: pd.DataFrame, expo: pd.DataFrame | None = None) -> dict:
    """Counts, rates per player-hour in scope (10 FPS), and role_funnel_stats for one sample."""
    s = dict(n=len(core), n_CB=int((core.role_group == "CB").sum()) if len(core) else 0,
             n_FBWB=int((core.role_group != "CB").sum()) if len(core) else 0)
    if expo is not None and len(expo):
        e = expo.assign(grp=expo.role_group.where(expo.role_group == "CB", "FB/WB")).groupby("grp").player_frames.sum()
        hours = e / (io.FPS * 3600)
        s["per_player_hour_CB"] = s["n_CB"] / hours.get("CB", np.nan)
        s["per_player_hour_FBWB"] = s["n_FBWB"] / hours.get("FB/WB", np.nan)
    if len(core):
        s.update(role_funnel_stats(core))
    return s


def fit_logit(X: np.ndarray, y: np.ndarray, iters: int = 50) -> np.ndarray | None:
    """Unweighted logistic regression by Newton-Raphson in numpy. Returns the coefficients, or None if the fit
    fails, does not converge to finite values, or separates (any |coefficient| > 15)."""
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        try:
            step = np.linalg.solve(H, X.T @ (y - p))
        except np.linalg.LinAlgError:
            return None
        b = b + step
        if np.max(np.abs(step)) < 1e-8:
            break
    if not np.all(np.isfinite(b)) or np.max(np.abs(b)) > 15:
        return None
    return b


def logistic(df: pd.DataFrame, iters: int = 50) -> dict:
    """Logistic regression of exploited on CB (vs FB/WB) and medium block (vs low), non-disrupted rows only.
    Returns log-odds coefficients; NaN if the fit fails or separates."""
    d = df[~_as_bool(df.disrupted)]
    names = ["intercept", "CB", "medium_block"]
    if d.empty:
        return dict.fromkeys(names, np.nan)
    X = np.column_stack([np.ones(len(d)), (d.role_group == "CB").to_numpy(float),
                         (d.block == "medium_block").to_numpy(float)])
    b = fit_logit(X, d.outcome.eq("exploited").to_numpy(float), iters)
    return dict.fromkeys(names, np.nan) if b is None else dict(zip(names, b))



def logistic_ball_depth(df: pd.DataFrame, iters: int = 50) -> dict:
    """Spec section 15: exploited ~ CB + medium_block + ball_depth (metres from the defending goal at t, linear),
    non-disrupted rows only; rows with missing ball_depth are dropped (count logged). Log-odds coefficients;
    NaN if the fit fails or separates."""
    names = ["intercept", "CB", "medium_block", "ball_depth"]
    d = df[~_as_bool(df.disrupted)]
    n0 = len(d)
    d = d[d.ball_depth.notna()]
    if len(d) < n0:
        log.info("logistic_ball_depth: dropped %d rows with missing ball_depth", n0 - len(d))
    if d.empty:
        return dict.fromkeys(names, np.nan)
    X = np.column_stack([np.ones(len(d)), (d.role_group == "CB").to_numpy(float),
                         (d.block == "medium_block").to_numpy(float), d.ball_depth.to_numpy(float)])
    b = fit_logit(X, d.outcome.eq("exploited").to_numpy(float), iters)
    return dict.fromkeys(names, np.nan) if b is None else dict(zip(names, b))

# ---------------------------------------------------------------- resampling


def resample_matches(df: pd.DataFrame, rng: np.random.Generator, cluster: str = "match_id") -> pd.DataFrame:
    """One cluster resample: draw as many matches as there are, with replacement; keep every row of each draw."""
    ids = df[cluster].unique()
    draw = rng.choice(ids, size=len(ids), replace=True)
    groups = dict(tuple(df.groupby(cluster)))
    return pd.concat([groups[i].assign(_draw=k) for k, i in enumerate(draw)], ignore_index=True)


def match_cluster_bootstrap(df: pd.DataFrame, stat_fn: Callable[[pd.DataFrame], dict], n: int = 1000, seed: int = 0,
                            cluster: str = "match_id", level: float = 0.95) -> pd.DataFrame:
    """Percentile intervals from n match resamples. Columns: stat, estimate, lo, hi, n_valid."""
    rng = np.random.default_rng(seed)
    est = stat_fn(df)
    draws = pd.DataFrame([stat_fn(resample_matches(df, rng, cluster)) for _ in range(n)])
    a = (1 - level) / 2
    rows = []
    for k, v in est.items():
        x = pd.to_numeric(draws[k], errors="coerce").dropna()
        rows.append(dict(stat=k, estimate=v, lo=x.quantile(a) if len(x) else np.nan,
                         hi=x.quantile(1 - a) if len(x) else np.nan, n_valid=len(x)))
    out = pd.DataFrame(rows)
    out.attrs["draws"] = draws
    return out


def leave_one_team_out(df: pd.DataFrame, stat_fn: Callable[[pd.DataFrame], dict], team_col: str = "team_id") -> pd.DataFrame:
    """Re-estimate without each team's step-outs as defender. Rows where the team attacks (the other team's
    step-outs in its matches) are kept. One row per team left out."""
    rows = []
    for team in sorted(df[team_col].dropna().unique()):
        rest = df[df[team_col] != team]
        rows.append(dict(team_left_out=team, n_removed=int((df[team_col] == team).sum()), **stat_fn(rest)))
    return pd.DataFrame(rows)
