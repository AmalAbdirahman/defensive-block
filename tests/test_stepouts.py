import numpy as np

from defensive_block import backline, stepouts
from conftest import BASE_DEPTH, LB, LCB, RB, RCB, ramp

N = 100


def genuine_depth():
    # LCB moves 5 m forward over 1.5 s (frames 30 to 45); the others hold.
    return {LCB: ramp(N, 30, 45, BASE_DEPTH, BASE_DEPTH + 5.0)}


def test_genuine_step_out_flagged(make_match):
    so = stepouts.step_outs(backline.back_line(make_match(n_frames=N, depth=genuine_depth())))
    assert len(so) == 1
    row = so.iloc[0]
    assert row.player_id == LCB
    assert row.role_group == "CB"
    assert row.frame == 42  # rel_depth first reaches 4.0 m at 30 + 15 * 4/5
    assert row.rel_depth >= 4.0
    assert row.forward_m >= 2.5


def test_lagging_defender_not_flagged(make_match):
    drop = ramp(N, 30, 45, BASE_DEPTH, BASE_DEPTH - 5.0)
    m = make_match(n_frames=N, depth={LB: drop, RCB: drop, RB: drop})
    bl = backline.back_line(m)
    assert bl[bl.player_id == LCB].rel_depth.max() >= 4.0  # relative depth alone would fire
    assert len(stepouts.step_outs(bl)) == 0


def test_refractory_period(make_match):
    d = np.full(N, BASE_DEPTH)
    d[30:41] = np.linspace(BASE_DEPTH, BASE_DEPTH + 5, 11)
    d[41:46] = np.linspace(BASE_DEPTH + 5, BASE_DEPTH, 5)
    d[52:61] = np.linspace(BASE_DEPTH, BASE_DEPTH + 5, 9)
    d[61:] = BASE_DEPTH + 5
    bl = backline.back_line(make_match(n_frames=N, depth={LCB: d}))
    no_refractory = stepouts.step_outs(bl, refractory_s=0.0)
    assert len(no_refractory) == 2
    gap_s = (no_refractory.frame.iloc[1] - no_refractory.frame.iloc[0]) / 10
    assert 1.5 <= gap_s <= 2.5
    assert len(stepouts.step_outs(bl)) == 1


def test_ball_in_attacking_half_excluded(make_match):
    m = make_match(n_frames=N, depth=genuine_depth(), ball_x=10.0)
    assert len(stepouts.step_outs(backline.back_line(m))) == 0


def test_non_block_phase_excluded(make_match):
    m = make_match(n_frames=N, depth=genuine_depth(), phase_type="high_block")
    assert len(stepouts.step_outs(backline.back_line(m))) == 0


def test_visibility_adjacent_neighbours(make_match):
    # CB stepper: two nearest by lateral position are RCB (14 m) and LB (15 m).
    f = np.arange(N)
    hidden_in_window = ~((f >= 36) & (f <= 47))  # 11 of the 21 window frames (37 to 57) undetected
    m = make_match(n_frames=N, depth=genuine_depth(), detected={RCB: hidden_in_window})
    so = stepouts.step_outs(backline.back_line(m))
    row = so.iloc[0]
    assert row.n_neighbours == 2
    assert set(row.neighbour_ids) == {RCB, LB}
    assert row.stepper_det == 1.0
    assert np.isclose(row.neighbour_det_min, 10 / 21)
    assert not row.core_visible

    # Undetected only outside t-0.5 s to t+1.5 s: still core visible.
    detected_in_window_only = (f >= 37) & (f <= 57)
    m = make_match(n_frames=N, depth=genuine_depth(), detected={RCB: detected_in_window_only})
    row = stepouts.step_outs(backline.back_line(m)).iloc[0]
    assert np.isclose(row.neighbour_det_min, 1.0)
    assert row.core_visible

    # FB stepper: one neighbour, the LCB.
    m = make_match(n_frames=N, depth={LB: ramp(N, 30, 45, BASE_DEPTH, BASE_DEPTH + 5.0)})
    row = stepouts.step_outs(backline.back_line(m)).iloc[0]
    assert row.role_group == "FB"
    assert row.n_neighbours == 1
    assert list(row.neighbour_ids) == [LCB]


def test_step_outs_attrition_logged(make_match):
    so = stepouts.step_outs(backline.back_line(make_match(n_frames=N, depth=genuine_depth())))
    steps = [r["step"] for r in so.attrs["attrition"]]
    assert "forward_rule" in steps and "refractory" in steps


def test_extrapolated_baseline_not_flagged(make_match):
    # Same genuine move, but the LCB is undetected (extrapolated) until frame 32, so the baseline frame of W
    # (frame 22, where min rel_depth and min depth are first taken) is not a detected frame.
    f = np.arange(N)
    m = make_match(n_frames=N, depth=genuine_depth(), detected={LCB: f > 32})
    bl = backline.back_line(m)
    assert len(stepouts.step_outs(bl, baseline_detected=False)) == 1
    so = stepouts.step_outs(bl)
    assert len(so) == 0
    steps = {a["step"]: a for a in so.attrs["attrition"]}
    assert (steps["baseline_detected"]["before"], steps["baseline_detected"]["after"]) == (1, 0)
