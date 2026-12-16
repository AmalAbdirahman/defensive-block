"""Robustness helpers on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from conftest import BASE_DEPTH, LCB, build_match, ramp
from defensive_block import robustness


def toy(sizes: dict[int, int]) -> pd.DataFrame:
    rows = []
    for mid, n in sizes.items():
        for i in range(n):
            rows.append(dict(match_id=mid, team_id=mid * 10 + i % 2, role_group="CB" if i % 3 == 0 else "FB",
                             block="low_block" if i % 2 else "medium_block", disrupted=i % 5 == 0,
                             outcome="exploited" if i % 4 == 0 else "held_or_recycled"))
    return pd.DataFrame(rows)


def test_bootstrap_resamples_matches_not_rows():
    df = toy({1: 3, 2: 40})
    rng = np.random.default_rng(1)
    for _ in range(20):
        r = robustness.resample_matches(df, rng)
        assert r._draw.nunique() == 2  # as many draws as matches
        for _, g in r.groupby("_draw"):
            mid = g.match_id.iloc[0]
            assert g.match_id.nunique() == 1 and len(g) == (df.match_id == mid).sum()  # whole matches only


def test_bootstrap_reproducible_with_seed():
    df = toy({1: 10, 2: 12, 3: 8})
    a = robustness.match_cluster_bootstrap(df, robustness.role_funnel_stats, n=50, seed=7)
    b = robustness.match_cluster_bootstrap(df, robustness.role_funnel_stats, n=50, seed=7)
    pd.testing.assert_frame_equal(a, b)
    c = robustness.match_cluster_bootstrap(df, robustness.role_funnel_stats, n=50, seed=8)
    assert not a.lo.equals(c.lo) or not a.hi.equals(c.hi)


def test_leave_one_team_out_drops_both_roles():
    # Match 1: team 10 and team 11 both step out. Leaving team 10 out removes its step-outs as defender in every
    # role (CB and FB) and keeps team 11's step-outs in the same match (where team 10 attacks).
    df = pd.DataFrame(dict(match_id=[1, 1, 1, 2], team_id=[10, 10, 11, 12], role_group=["CB", "FB", "CB", "FB"],
                           block="low_block", disrupted=False, outcome="exploited"))
    seen = []
    out = robustness.leave_one_team_out(df, lambda d: seen.append(d.copy()) or dict(n=len(d)))
    loo10 = seen[list(out.team_left_out).index(10)]
    assert 10 not in set(loo10.team_id)
    assert set(loo10.team_id) == {11, 12} and (loo10.match_id == 1).sum() == 1
    assert out.set_index("team_left_out").n_removed.to_dict() == {10: 2, 11: 1, 12: 1}


def test_threshold_grid_shapes():
    def loader(mid, data_dir):
        return build_match(100, depth={LCB: ramp(100, 30, 45, BASE_DEPTH, BASE_DEPTH + 4.5)})

    g = robustness.threshold_grid([999], thresholds=(3.5, 4.0, 5.0), forwards=(2.0, 2.5, 3.0), loader=loader)
    assert len(g) == 9
    assert {"threshold", "forward", "n", "n_CB", "n_all"} <= set(g.columns)
    assert g.set_index(["threshold", "forward"]).loc[(4.0, 2.5), "n"] == 1
    cells = g.set_index(["threshold", "forward"])
    assert (cells.loc[5.0, "n_all"] == 0).all()  # a 4.5 m move never reaches rel_depth 5.0 m
    assert (cells.loc[3.5, "n_all"] == 1).all()
    assert len(g.attrs["rows"]) == g.n_all.sum()


def test_role_funnel_stats_rates():
    df = pd.DataFrame(dict(role_group=["CB", "CB", "FB", "WB", "FB"], block="low_block",
                           disrupted=[False, False, True, False, False],
                           outcome=["exploited", "held_or_recycled", "exploited", "exploited", "won_or_backward"]))
    s = robustness.role_funnel_stats(df)
    assert s["disruption_CB"] == 0 and s["disruption_FB/WB"] == 1 / 3
    assert s["exploited_CB"] == 0.5 and s["exploited_FB/WB"] == 0.5  # disrupted FB row excluded
    assert s["exploited_gap_CB_minus_FBWB"] == 0


def test_logistic_ball_depth_recovers_coefficients_and_skips_disrupted():
    rng = np.random.default_rng(1)
    n = 4000
    cb = rng.random(n) < 0.3
    med = rng.random(n) < 0.4
    bd = rng.uniform(10, 50, n)
    lin = -1.0 + 1.0 * cb - 0.3 * med + 0.02 * bd
    y = rng.random(n) < 1 / (1 + np.exp(-lin))
    df = pd.DataFrame(dict(role_group=np.where(cb, "CB", "FB"), block=np.where(med, "medium_block", "low_block"),
                           ball_depth=bd, outcome=np.where(y, "exploited", "held_or_recycled"), disrupted=False))
    b = robustness.logistic_ball_depth(df)
    assert b["CB"] == pytest.approx(1.0, abs=0.2)
    assert b["ball_depth"] == pytest.approx(0.02, abs=0.01)
    # Disrupted rows are ignored, even when they would flip the CB effect.
    noise = df[df.role_group == "CB"].assign(disrupted=True, outcome="held_or_recycled")
    assert robustness.logistic_ball_depth(pd.concat([df, noise]))["CB"] == pytest.approx(b["CB"])
    # Missing ball depth is dropped, not imputed.
    assert np.isfinite(robustness.logistic_ball_depth(df.assign(ball_depth=df.ball_depth.where(df.index % 10 > 0)))["CB"])
