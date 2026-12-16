"""Funnel stage 1 (disruption) and the independent 5 s outcome on synthetic matches."""
from __future__ import annotations

import pandas as pd

from conftest import AWAY, BASE_DEPTH, DM, HOME, LCB, RB, RCB, build_match, make_events, ramp
from defensive_block import cover, outcomes
from test_cover import N, T, so_table


def match_with(events_rows, **kw):
    depth = {LCB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0, **kw.pop("depth", {})}
    return build_match(N, depth=depth, events=make_events(events_rows), **kw)


def test_disrupted_removed_before_stage2():
    win = dict(frame_start=T - 2, frame_end=T + 10, event_type="on_ball_engagement", player_id=LCB, team_id=HOME,
               end_type="direct_regain")
    m = match_with([win])
    so = so_table(m, LCB, RB)
    st1 = outcomes.disruption(so, m.events)
    assert st1.set_index("player_id").disrupted.to_dict() == {LCB: True, RB: False}
    assert st1.set_index("player_id").disruption_frame[LCB] == T + 10
    out = cover.cover(so, m.tracking, m.events)
    assert list(out.player_id) == [RB]
    assert out.attrs["attrition"][0]["before"] == 2 and out.attrs["attrition"][0]["after"] == 1


def test_disruption_window_and_types():
    late = dict(frame_start=T, frame_end=T + 20, event_type="on_ball_engagement", player_id=LCB, team_id=HOME,
                end_type="direct_regain")
    m = match_with([late])
    assert not outcomes.disruption(so_table(m, LCB), m.events).disrupted.iloc[0]  # 2.0 s > 1.5 s
    backward = dict(late, frame_end=T + 12, end_type=None, force_backward=True)
    m = match_with([backward])
    r = outcomes.disruption(so_table(m, LCB), m.events).iloc[0]
    assert r.disrupted and r.disruption_type == "forced_backward"
    intercept = dict(frame_start=T + 5, frame_end=T + 9, event_type="player_possession", player_id=LCB,
                     team_id=HOME, start_type="pass_interception", end_type="pass")
    m = match_with([intercept])
    assert outcomes.disruption(so_table(m, LCB), m.events).disrupted.iloc[0]
    # A team-mate's regain is not the stepper's disruption.
    m = match_with([dict(intercept, player_id=RCB)])
    assert not outcomes.disruption(so_table(m, LCB), m.events).disrupted.iloc[0]


def test_outcome_independent_of_response():
    shot = dict(frame_start=T + 10, frame_end=T + 20, event_type="player_possession", player_id=21, team_id=AWAY,
                start_type="pass_reception", end_type="shot")
    m = match_with([shot])
    so = so_table(m, LCB)
    base = outcomes.outcomes(so, m.tracking, m.events)
    for resp in ("covered", "uncovered", None):
        alt = outcomes.outcomes(so.assign(response=resp), m.tracking, m.events)
        pd.testing.assert_frame_equal(alt, base)
        assert "response" not in alt.columns
    assert base.outcome.iloc[0] == "exploited" and base.outcome_reason.iloc[0] == "shot"


def test_outcome_won_held_and_tie():
    regain = dict(frame_start=T + 12, frame_end=T + 18, event_type="player_possession", player_id=RCB,
                  team_id=HOME, start_type="recovery", end_type="pass")
    m = match_with([regain])
    r = outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).iloc[0]
    assert (r.outcome, r.outcome_frame) == ("won_or_backward", T + 12)

    m = match_with([])
    assert outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).outcome.iloc[0] == "held_or_recycled"

    late = dict(regain, frame_start=T + 60)  # after 5 s
    m = match_with([late])
    assert outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).outcome.iloc[0] == "held_or_recycled"

    lb_pass = dict(frame_start=T + 2, frame_end=T + 12, event_type="player_possession", player_id=21, team_id=AWAY,
                   start_type="pass_reception", end_type="pass", last_line_break=True, pass_outcome="successful")
    m = match_with([regain, lb_pass])
    r = outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).iloc[0]
    assert (r.outcome, r.outcome_reason) == ("exploited", "last_line_break_pass")  # same frame: exploited wins


def test_outcome_ball_into_frozen_corridor():
    # The line drops after t; the ball reaches the frozen corridor (not the dropped line).
    drop = ramp(N, T, T + 20, BASE_DEPTH, BASE_DEPTH - 8)
    m = match_with([], depth={RCB: drop}, ball_x=ramp(N, T, T + 30, -10.0, -32.0), ball_y=4.0)
    r = outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).iloc[0]
    assert (r.outcome, r.outcome_reason) == ("exploited", "ball_in_corridor")


def test_outcome_run_into_corridor():
    run = dict(frame_start=T + 5, frame_end=T + 25, event_type="off_ball_run", player_id=21, team_id=AWAY)
    m = build_match(N, depth={LCB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0}, events=make_events([run]))
    # Move the striker (AWAY 21) into the LCB corridor during the run.
    tr = m.tracking.copy()
    sel = (tr.player_id == 21) & tr.frame.between(T + 15, N)
    tr.loc[sel, ["x", "y"]] = [-34.0, 5.0]
    m.tracking = tr
    r = outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).iloc[0]
    assert (r.outcome, r.outcome_reason, r.outcome_frame) == ("exploited", "run_into_corridor", T + 15)


def _ball_through_corridor(events_rows):
    drop = ramp(N, T, T + 20, BASE_DEPTH, BASE_DEPTH - 8)
    return match_with(events_rows, depth={RCB: drop}, ball_x=ramp(N, T, T + 30, -10.0, -32.0), ball_y=4.0)


def test_clearance_through_corridor_not_exploited():
    # The defending team has the ball (possession from t, so it is not a regain) when it enters the corridor.
    clear = dict(frame_start=T, frame_end=T + 40, event_type="player_possession", player_id=RCB, team_id=HOME,
                 start_type="pass_reception", end_type="clearance")
    m = _ball_through_corridor([clear])
    r = outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).iloc[0]
    assert r.outcome == "held_or_recycled"


def test_attacking_possession_through_corridor_exploited():
    att = dict(frame_start=T + 1, frame_end=T + 40, event_type="player_possession", player_id=21, team_id=AWAY,
               start_type="pass_reception", end_type="pass")
    m = _ball_through_corridor([att])
    r = outcomes.outcomes(so_table(m, LCB), m.tracking, m.events).iloc[0]
    assert (r.outcome, r.outcome_reason) == ("exploited", "ball_in_corridor")


def _lcb_match(ball_x, ball_y=7.0, **kw):
    # LCB moves from depth 20 to 26 between frames 20 and T (x from -32.5 to -26.5), y = 7.
    return build_match(N, depth={LCB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0}, ball_x=ball_x, ball_y=ball_y, **kw)


def test_stepout_type_press_near_ball():
    m = _lcb_match(ball_x=-24.5)  # 2 m ahead of him at t
    r = outcomes.stepout_type(so_table(m, LCB), m.tracking).iloc[0]
    assert abs(r.dist_to_ball - 2.0) < 1e-9 and r.type == "press"


def test_stepout_type_press_by_closing_speed():
    m = _lcb_match(ball_x=-14.5)  # 12 m away at t, but he has been running at the ball at 6 m/s
    r = outcomes.stepout_type(so_table(m, LCB), m.tracking).iloc[0]
    assert r.dist_to_ball > 5.0 and r.closing_speed > 2.0 and r.type == "press"


def test_stepout_type_mark_when_ball_moves_with_him():
    m = _lcb_match(ball_x=ramp(N, 20, T, -32.5 + 15.0, -26.5 + 15.0))  # stays 15 m ahead
    r = outcomes.stepout_type(so_table(m, LCB), m.tracking).iloc[0]
    assert abs(r.dist_to_ball - 15.0) < 1e-9 and abs(r.closing_speed) < 0.5 and r.type == "mark"


def test_stepout_type_unknown_without_ball():
    m = _lcb_match(ball_x=-24.5)
    m.tracking = m.tracking[~((m.tracking.player_id == -1) & (m.tracking.frame == T))]
    r = outcomes.stepout_type(so_table(m, LCB), m.tracking).iloc[0]
    assert r.type == "unknown"
