"""No-step-out baseline on synthetic data."""
from __future__ import annotations

import numpy as np
import pandas as pd

from conftest import BASE_DEPTH, HOME, LCB, build_match, ramp
from defensive_block import backline, baseline, cover

N = 200


def _so(frames):
    return pd.DataFrame(dict(team_id=HOME, frame=frames))


def test_controls_exclude_step_out_windows():
    bl = backline.back_line(build_match(N))
    a = baseline.control_anchors(bl, _so([]))
    assert list(a.frame) == [0, 20, 40, 60, 80, 100, 120, 140, 160, 180]
    a = baseline.control_anchors(bl, _so([100]))
    assert list(a.frame) == [0, 20, 40, 160, 180]  # |a - 100| <= 50 frames removed
    # A defender 5 m ahead of the line between frames 34 and 56 removes anchors whose window [a - 20, a + 50]
    # touches that spell, even with no detected step-out.
    bump = np.interp(np.arange(N), [30, 40, 50, 60], [BASE_DEPTH, BASE_DEPTH + 5, BASE_DEPTH + 5, BASE_DEPTH])
    bl = backline.back_line(build_match(N, depth={LCB: bump}))
    a = baseline.control_anchors(bl, _so([]))
    assert list(a.frame) == [80, 100, 120, 140, 160, 180]
    assert a.attrs["attrition"]["quiet"] == 6


def test_control_corridor_matches_step_out_corridor_for_same_geometry():
    m = build_match(N, depth={LCB: ramp(N, 20, 30, BASE_DEPTH, 26.0)})
    bl = backline.back_line(m)
    ctrl = baseline.control_corridors(pd.DataFrame(dict(frame=[30], team_id=[HOME])), bl)
    assert set(ctrl.role) == {"LB", "LCB", "RCB", "RB"}
    c = ctrl[ctrl.player_id == LCB].iloc[0]
    r = m.tracking[(m.tracking.frame == 30) & (m.tracking.player_id == LCB)].iloc[0]
    so = dict(match_id=999, team_id=HOME, player_id=LCB, role="LCB", role_group="CB", period=1, frame=30,
              block="low_block", attack_dir="left_to_right", x=r.x, y=r.y)
    ref = cover.vacated_corridor(so, m.tracking[m.tracking.frame == 30])
    assert c.branch == ref["branch"] == "CB"
    assert (c.y_lo, c.y_hi, c.u_max) == (ref["y_lo"], ref["y_hi"], ref["u_max"])
    assert bool(c.core_visible) and c.n_neighbours == 2


def _strata_rows(n, grp, block, band, poss, exploited, match_id=1):
    return pd.DataFrame(dict(grp=grp, role_group="CB" if grp == "CB" else "FB", block=block, depth_band=band,
                             att_poss=poss, exploited=exploited, match_id=match_id, ball_depth=20.0), index=range(n))


def test_reweighting_matches_strata_distribution():
    steps = pd.concat([_strata_rows(3, "CB", "low_block", "<25", True, True),
                       _strata_rows(1, "CB", "medium_block", "<25", True, False),
                       _strata_rows(2, "CB", "low_block", ">=35", False, True)], ignore_index=True)  # no controls
    ctrls = pd.concat([_strata_rows(10, "CB", "low_block", "<25", True, False),
                       _strata_rows(30, "CB", "medium_block", "<25", True, True),
                       _strata_rows(5, "CB", "low_block", "25-35", False, True)], ignore_index=True)
    w = baseline.control_weights(steps, ctrls)
    keys = ["block", "depth_band", "att_poss"]
    wsum = w.groupby([ctrls[k] for k in keys]).sum()
    assert np.isclose(wsum[("low_block", "<25", True)], 0.75)
    assert np.isclose(wsum[("medium_block", "<25", True)], 0.25)
    assert np.isclose(wsum[("low_block", "25-35", False)], 0.0)
    r = baseline.matched_rates(steps, ctrls)
    assert r["n_step_CB"] == 4 and r["n_dropped_CB"] == 2
    assert np.isclose(r["step_CB"], 0.75) and np.isclose(r["control_CB"], 0.25)  # 0.75 * 0 + 0.25 * 1
    assert np.isclose(r["diff_CB"], 0.5)


def test_bootstrap_resamples_whole_matches():
    steps = pd.concat([_strata_rows(2, "CB", "low_block", "<25", True, True, match_id=m) for m in (1, 2, 3)],
                      ignore_index=True)
    ctrls = pd.concat([_strata_rows(5 * m, "CB", "low_block", "<25", True, m % 2 == 0, match_id=m)
                       for m in (1, 2, 3)], ignore_index=True)
    seen = []

    def spy(df):
        seen.append(df)
        return baseline.stat(df, with_logit=False)

    out = baseline.bootstrap(steps, ctrls, n=25, seed=3, stat_fn=spy)
    full = baseline.combined(steps, ctrls)
    for d in seen[1:]:
        for _, g in d.groupby("_draw"):
            mid = g.match_id.iloc[0]
            assert g.match_id.nunique() == 1
            assert len(g) == (full.match_id == mid).sum()  # step-outs and controls of the match together
            assert g.is_step.sum() == 2
    assert set(out.stat) >= {"diff_CB", "step_CB", "control_CB"}


def test_past_only_anchor_ignores_future_moves():
    from defensive_block.backline import REFERENCE_ROLES

    # LCB 5 m ahead of the line between frames 34 and 56. The primary rule drops anchors 0 to 60 (their 5 s
    # future window touches the spell); the past-only rule looks back 2 s only, so anchor 20, whose move is
    # entirely in its future, is kept, and so is anchor 0.
    bump = np.interp(np.arange(N), [30, 40, 50, 60], [BASE_DEPTH, BASE_DEPTH + 5, BASE_DEPTH + 5, BASE_DEPTH])
    bl = backline.back_line(build_match(N, depth={LCB: bump}))
    past = dict(after_s=0.0, quiet_roles=REFERENCE_ROLES, exclude="past")
    a = baseline.control_anchors(bl, _so([]), **past)
    assert 0 in set(a.frame) and 20 in set(a.frame)
    assert not {40, 60} & set(a.frame)  # the spell is inside [a - 2 s, a]
    assert {80, 100, 120} <= set(a.frame)
    primary = baseline.control_anchors(bl, _so([]))
    assert 20 not in set(primary.frame)
    # Only step-outs before or at the anchor exclude it.
    a = baseline.control_anchors(backline.back_line(build_match(N)), _so([100]), **past)
    assert list(a.frame) == [0, 20, 40, 60, 80, 160, 180]  # 100, 120, 140 are 0 to 5 s after the step-out


def test_past_only_ignores_wingbacks_for_quiet_rule():
    from conftest import default_players
    from defensive_block.backline import REFERENCE_ROLES

    players = default_players(N) + [dict(player_id=16, team_id=HOME, role="LWB", start_frame=0, end_frame=N - 1)]
    bl = backline.back_line(build_match(N, players=players, depth={16: BASE_DEPTH + 8}, y={16: 30.0}))
    assert len(baseline.control_anchors(bl, _so([]))) == 0  # a high wing-back blocks every primary anchor
    past = baseline.control_anchors(bl, _so([]), after_s=0.0, quiet_roles=REFERENCE_ROLES, exclude="past")
    assert len(past) == 10


def test_attacking_in_possession_spans_inclusive_and_ignores_own_team():
    from conftest import AWAY, make_events

    ev = make_events([
        dict(frame_start=10, frame_end=20, event_type="player_possession", player_id=21, team_id=AWAY),
        dict(frame_start=30, frame_end=40, event_type="player_possession", player_id=LCB, team_id=HOME),
        dict(frame_start=50, frame_end=60, event_type="off_ball_run", player_id=21, team_id=AWAY),
    ])
    got = baseline.attacking_in_possession(ev, HOME, [9, 10, 20, 21, 35, 55])
    assert got.tolist() == [False, True, True, False, False, False]
    assert baseline.attacking_in_possession(ev.iloc[0:0], HOME, [10]).tolist() == [False]


def test_logit_terms_recovers_interaction():
    rng = np.random.default_rng(3)
    n = 6000
    st, cb = rng.random(n) < 0.5, rng.random(n) < 0.4
    med, bd = rng.random(n) < 0.4, rng.uniform(10, 50, n)
    lin = -1.0 + 0.3 * st + 0.0 * cb + 0.8 * (st & cb) + 0.2 * med - 0.02 * bd
    df = pd.DataFrame(dict(is_step=st, grp=np.where(cb, "CB", "FB/WB"), block=np.where(med, "medium_block", "low_block"),
                           ball_depth=bd, exploited=rng.random(n) < 1 / (1 + np.exp(-lin))))
    b = baseline.logit_terms(df)
    assert abs(b["logit_step_out_x_cb"] - 0.8) < 0.3
    assert abs(b["logit_ball_depth"] + 0.02) < 0.01
    # Perfect separation returns NaN rather than a huge coefficient.
    sep = df.assign(exploited=df.is_step)
    assert np.isnan(baseline.logit_terms(sep)["logit_step_out"])
