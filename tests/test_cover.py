"""Cover clock, frozen corridor and both cover branches on synthetic matches."""
from __future__ import annotations

import inspect

import numpy as np
import pandas as pd
import pytest

from conftest import AWAY, BASE_DEPTH, DM, HOME, LB, LCB, RB, RCB, build_match, default_players, make_events, ramp
from defensive_block import cover
from defensive_block.backline import ROLE_GROUP
from defensive_block.io import BALL_ID

N = 100
T = 30  # step-out frame in every test


def so_row(match, pid, t=T) -> dict:
    """A step-out row as stepouts.step_outs() would emit it (keys only)."""
    tr = match.tracking
    r = tr[(tr.frame == t) & (tr.player_id == pid)].iloc[0]
    return dict(match_id=match.match_id, team_id=HOME, player_id=pid, role=r.role, role_group=ROLE_GROUP[r.role],
                period=1, frame=t, block="low_block", attack_dir="left_to_right", x=r.x, y=r.y)


def so_table(match, *pids) -> pd.DataFrame:
    return pd.DataFrame([so_row(match, p) for p in pids])


def lcb_steps(**kw):
    """LCB steps from depth 20 to 26 between frames 20 and T; DM screens at depth 35."""
    depth = {LCB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0, **kw.pop("depth", {})}
    return build_match(N, depth=depth, **kw)


def test_frozen_corridor():
    # The rest of the back line drops 5 m after t.
    drop = ramp(N, T, T + 20, BASE_DEPTH, BASE_DEPTH - 5)
    m = lcb_steps(depth={LB: drop, RCB: drop, RB: drop})
    still = lcb_steps()
    row = so_row(m, LCB)
    c_drop = cover.vacated_corridor(row, m.tracking)
    c_still = cover.vacated_corridor(row, still.tracking)
    for k in ("y_lo", "y_hi", "line_u", "u_max"):
        assert c_drop[k] == pytest.approx(c_still[k])
    assert c_drop["line_u"] == pytest.approx(BASE_DEPTH - 52.5)
    assert (c_drop["y_lo"], c_drop["y_hi"]) == (-7.0, 22.0)
    # The stage 2 table reports the same frozen geometry, not the dropped line.
    out = cover.cover(so_table(m, LCB), m.tracking, m.events)
    assert out.line_u.iloc[0] == pytest.approx(BASE_DEPTH - 52.5)


def test_clock_stops_on_possession_change():
    ev = make_events([dict(frame_start=T + 8, frame_end=T + 15, event_type="player_possession", player_id=RCB,
                           team_id=HOME, start_type="pass_interception", end_type="pass")])
    m = lcb_steps(events=ev)
    clock = cover.cover_clock(so_row(m, LCB), m.tracking, m.events)
    assert clock["clock_s"] == pytest.approx(0.8)
    assert clock["stop_reason"] == "possession_change"


def test_attacking_possession_does_not_stop_clock():
    ev = make_events([dict(frame_start=T + 8, frame_end=T + 15, event_type="player_possession", player_id=21,
                           team_id=AWAY, start_type="pass_reception", end_type="pass")])
    m = lcb_steps(events=ev)
    assert cover.cover_clock(so_row(m, LCB), m.tracking, m.events)["stop_reason"] == "max_time"


def test_clock_stops_when_ball_enters_corridor():
    ball_x = ramp(N, T, T + 20, -10.0, -45.0)  # behind the line (u <= -31) from about T + 12
    m = lcb_steps(ball_x=ball_x, ball_y=5.0)
    clock = cover.cover_clock(so_row(m, LCB), m.tracking, m.events)
    expected = int(np.flatnonzero(ball_x <= BASE_DEPTH - 52.5 + cover.DEPTH_TOL)[0])
    assert clock["stop_reason"] == "ball_in_corridor"
    assert clock["clock_frame"] == expected
    assert T < expected < T + 30


def test_ball_outside_corridor_laterally_does_not_stop_clock():
    m = lcb_steps(ball_x=ramp(N, T, T + 20, -10.0, -45.0), ball_y=-20.0)  # behind RCB, not in the LCB corridor
    assert cover.cover_clock(so_row(m, LCB), m.tracking, m.events)["stop_reason"] == "max_time"


def test_clock_caps_at_3s():
    m = lcb_steps()
    clock = cover.cover_clock(so_row(m, LCB), m.tracking, m.events)
    assert clock["clock_s"] == pytest.approx(3.0)
    assert clock["clock_frame"] == T + 30
    assert clock["stop_reason"] == "max_time"


def test_precovered_gap_credited():
    # RCB and LB narrow the gap during the 2 s build-up, before t; the clock stops at 0.3 s.
    y = {RCB: ramp(N, 10, 28, -7.0, 0.0), LB: ramp(N, 10, 28, 22.0, 13.0)}
    ev = make_events([dict(frame_start=T + 3, frame_end=T + 9, event_type="player_possession", player_id=RB,
                           team_id=HOME, start_type="recovery", end_type="pass")])
    m = lcb_steps(y=y, events=ev)
    out = cover.cover(so_table(m, LCB), m.tracking, m.events, w_cb=16.0, w_fb=20.0)
    r = out.iloc[0]
    assert r.clock_s == pytest.approx(0.3)
    assert r.width_m == pytest.approx(13.0)
    assert r.response == "covered" and r.cover_by == "width"
    # Same stop without the build-up narrowing: uncovered.
    wide = lcb_steps(events=ev)
    assert cover.cover(so_table(wide, LCB), wide.tracking, wide.events, w_cb=16.0).response.iloc[0] == "uncovered"


def test_cb_branch_inter_defender_gap():
    m = lcb_steps()
    so = so_table(m, LCB)
    r = cover.cover(so, m.tracking, m.events, w_cb=30.0, w_fb=0.1).iloc[0]
    assert r.branch == "CB"
    assert r.width_m == pytest.approx(29.0)  # LB at y 22 to RCB at y -7
    assert {r.left_id, r.right_id} == {RCB, LB}
    assert r.response == "covered"
    assert cover.cover(so, m.tracking, m.events, w_cb=28.0, w_fb=1000.0).response.iloc[0] == "uncovered"


def test_fb_branch_touchline_channel():
    lb_steps = {LB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0}
    m = build_match(N, depth=lb_steps)
    so = so_table(m, LB)
    corr = cover.vacated_corridor(so.iloc[0], m.tracking)
    assert corr["branch"] == "FB" and corr["cb_id"] == LCB
    assert (corr["y_lo"], corr["y_hi"]) == (7.0, 34.0)
    r = cover.cover(so, m.tracking, m.events, w_cb=1000.0, w_fb=28.0).iloc[0]
    assert r.width_m == pytest.approx(27.0) and r.response == "covered"
    assert cover.cover(so, m.tracking, m.events, w_cb=1000.0, w_fb=26.0).response.iloc[0] == "uncovered"
    # LCB slides towards the touchline after t: channel 16 m at the clock stop.
    slid = build_match(N, depth=lb_steps, y={LCB: ramp(N, T, T + 20, 7.0, 18.0)})
    r = cover.cover(so_table(slid, LB), slid.tracking, slid.events, w_fb=20.0).iloc[0]
    assert r.width_m == pytest.approx(16.0) and r.response == "covered"


def test_fb_branch_winger_behind_stepper_counts():
    players_extra = dict(player_id=16, team_id=HOME, role="LW", start_frame=0, end_frame=N - 1)
    players = default_players(N) + [players_extra]
    depth = {LB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0, 16: ramp(N, T, T + 20, 40.0, 19.0)}
    m = build_match(N, players=players, depth=depth, y={16: 25.0})
    r = cover.cover(so_table(m, LB), m.tracking, m.events, w_fb=5.0).iloc[0]
    assert r.response == "covered" and r.cover_by == "occupied" and r.cover_role == "LW"


def test_midfielder_drop_in_counts_as_cover():
    ev = make_events([dict(frame_start=T + 15, frame_end=T + 20, event_type="player_possession", player_id=RB,
                           team_id=HOME, start_type="recovery", end_type="pass")])
    m = lcb_steps(depth={DM: ramp(N, T, T + 10, 35.0, 18.0)}, y={DM: 3.0}, events=ev)
    r = cover.cover(so_table(m, LCB), m.tracking, m.events, w_cb=10.0).iloc[0]
    assert r.response == "covered"
    assert r.cover_by == "occupied"
    assert r.cover_player_id == DM and r.cover_role == "DM"


def test_midfielder_screening_ahead_is_not_cover():
    m = lcb_steps(y={DM: 3.0})  # DM stays at depth 35, ahead of the corridor
    r = cover.cover(so_table(m, LCB), m.tracking, m.events, w_cb=10.0).iloc[0]
    assert r.response == "uncovered" and not r.occupied


def test_cover_signature():
    params = list(inspect.signature(cover.cover).parameters.values())
    assert [p.name for p in params[:3]] == ["step_outs", "tracking", "events"]
    assert all(p.default is inspect.Parameter.empty for p in params[:3])
    assert all(p.default is not inspect.Parameter.empty for p in params[3:])
    defaults = {p.name: p.default for p in params[3:]}
    assert defaults["w_cb"] is None and defaults["w_fb"] is None
    m = lcb_steps()
    out = cover.cover(so_table(m, LCB), m.tracking, m.events)
    assert out.response.iloc[0] in {"covered", "uncovered"}


def test_cover_does_not_mutate_inputs():
    m = lcb_steps()
    so = so_table(m, LCB)
    so0, tr0 = so.copy(), m.tracking.copy()
    cover.cover(so, m.tracking, m.events)
    pd.testing.assert_frame_equal(so, so0)
    pd.testing.assert_frame_equal(m.tracking, tr0)
    assert BALL_ID in set(m.tracking.player_id)
