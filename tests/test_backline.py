import numpy as np
import pytest

from defensive_block import backline
from conftest import AWAY, BASE_DEPTH, HOME, LB, LCB, RB, RCB, default_players, ramp


def test_depth_direction(make_match):
    # Pure function: own goal on the left when attacking left to right.
    assert backline.depth_from_goal(-40.0, "left_to_right", 105.0) == pytest.approx(12.5)
    assert backline.depth_from_goal(-40.0, "right_to_left", 105.0) == pytest.approx(92.5)
    assert backline.depth_from_goal(40.0, "right_to_left", 106.0) == pytest.approx(13.0)

    # Through the match: the home team swaps sides at half time, depth stays 20 m.
    n = 100
    periods = np.where(np.arange(n) < 50, 1, 2)
    m = make_match(n_frames=n, periods=periods, home_team_side=("left_to_right", "right_to_left"))
    bl = backline.back_line(m)
    home = bl[bl.team_id == HOME]
    assert np.allclose(home.depth, BASE_DEPTH)
    p1 = home[home.period == 1]
    p2 = home[home.period == 2]
    assert (p1.x < 0).all() and (p2.x > 0).all()


def test_wingback_excluded_from_reference(make_match):
    n = 60
    base = make_match(n_frames=n)
    players = default_players(n) + [dict(player_id=17, team_id=HOME, role="LWB", start_frame=0, end_frame=n - 1)]
    with_wb = make_match(n_frames=n, players=players, depth={17: BASE_DEPTH + 10.0}, y={17: 30.0})

    bl0 = backline.back_line(base)
    bl1 = backline.back_line(with_wb)
    cb0 = bl0[bl0.player_id == LCB].set_index("frame").rel_depth
    cb1 = bl1[bl1.player_id == LCB].set_index("frame").rel_depth
    assert np.allclose(cb0.values, cb1.values)

    wb = bl1[bl1.player_id == 17]
    assert not wb.is_reference.any()
    assert np.allclose(wb.rel_depth, 10.0)


def test_role_change_after_substitution(make_match):
    n = 100
    players = [p for p in default_players(n) if p["player_id"] != RCB]
    players.append(dict(player_id=RCB, team_id=HOME, role="RCB", start_frame=0, end_frame=49))
    players.append(dict(player_id=16, team_id=HOME, role="RCB", start_frame=50, end_frame=n - 1))
    depth = {
        RCB: np.where(np.arange(n) <= 49, BASE_DEPTH, np.nan),
        # Present in tracking from frame 40 (e.g. a tracking glitch), on the pitch only from 50.
        16: np.where(np.arange(n) >= 40, BASE_DEPTH, np.nan),
    }
    m = make_match(n_frames=n, players=players, depth=depth, y={16: -7.0})
    bl = backline.back_line(m)

    sub = bl[bl.player_id == 16]
    assert sub.frame.min() == 50
    assert bl[bl.player_id == RCB].frame.max() == 49
    n_ref = bl[bl.is_reference & (bl.team_id == HOME)].groupby("frame").size()
    assert (n_ref == 4).all()


def test_ball_in_attacking_half_excluded(make_match):
    n = 60
    ball = np.where(np.arange(n) < 30, -10.0, 10.0)  # ball crosses halfway at frame 30
    m = make_match(n_frames=n, ball_x=ball)
    bl = backline.back_line(m)
    scoped = bl[bl.in_scope]
    assert scoped.frame.max() == 29
    assert not bl[bl.frame >= 30].in_scope.any()


def test_non_block_phase_excluded(make_match):
    bl = backline.back_line(make_match(n_frames=40, phase_type="high_block"))
    assert not bl.in_scope.any()

    bl_med = backline.back_line(make_match(n_frames=40, phase_type="medium_block"))
    assert bl_med[bl_med.team_id == HOME].in_scope.all()
    assert set(bl_med[bl_med.in_scope].block) == {"medium_block"}


def test_attacking_team_never_in_scope(make_match):
    bl = backline.back_line(make_match(n_frames=40))
    assert not bl[bl.team_id == AWAY].in_scope.any()


def test_no_downsampling(make_match):
    n = 80
    bl = backline.back_line(make_match(n_frames=n))
    frames = bl[(bl.player_id == LCB) & bl.in_scope].frame.to_numpy()
    assert np.array_equal(frames, np.arange(n))


def test_attrition_logged(make_match):
    bl = backline.back_line(make_match(n_frames=40, phase_type="high_block"))
    log = bl.attrs["attrition"]
    assert log and {"step", "before", "after", "reason"} <= set(log[0])


def test_back_line_does_not_mutate_input(make_match):
    m = make_match(n_frames=40)
    before = m.tracking.copy()
    backline.back_line(m)
    assert m.tracking.equals(before)
