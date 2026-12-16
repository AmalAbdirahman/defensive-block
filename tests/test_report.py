"""Analyst report and demo command on synthetic matches. No network, nothing read from data/."""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from conftest import AWAY, BASE_DEPTH, HOME, LCB, RB, build_match, make_events
from defensive_block import io, report
from defensive_block.__main__ import main

N = 120
COLUMNS = ["match_id", "team_id", "team", "period", "clock", "player_id", "player", "role", "block", "type",
           "dist_to_ball", "disrupted", "disruption_type", "outcome", "exploit_event", "exploit_clock",
           "exploit_after_s", "core_visible", "frame"]


def two_step_outs(events=None):
    """LCB steps out at frame 42 and returns; RB steps out at frame 75. Shot by the attackers at frame 50."""
    f = np.arange(N)
    depth = {LCB: np.interp(f, [30, 45, 50, 55], [BASE_DEPTH, BASE_DEPTH + 5, BASE_DEPTH + 5, BASE_DEPTH]),
             RB: np.interp(f, [65, 80], [BASE_DEPTH, BASE_DEPTH + 6])}
    if events is None:
        events = make_events([dict(frame_start=45, frame_end=50, event_type="player_possession", player_id=21,
                                   team_id=AWAY, start_type="pass_reception", end_type="shot")])
    return build_match(N, depth=depth, events=events)


def test_format_clock():
    assert report.format_clock(0) == "00:00"
    assert report.format_clock(18.9) == "00:18"
    assert report.format_clock(45 * 60) == "45:00"
    assert report.format_clock(3799.9) == "63:19"
    assert report.format_clock(np.nan) == ""


def test_parse_timestamp():
    assert io.parse_timestamp("01:03:19.90") == pytest.approx(3799.9)
    assert np.isnan(io.parse_timestamp(None))


def test_clock_from_tracking_timestamp_and_fallback():
    m = two_step_outs()
    assert report.match_clock(m, [42]) == pytest.approx([4.2])  # no timestamps: frames since period start
    m.clock = pd.Series(np.arange(N) / 10 + 600.0, index=pd.RangeIndex(N, name="frame"))
    assert report.match_clock(m, [42]) == pytest.approx([604.2])


def test_one_row_per_step_out_with_columns():
    rep = report.step_out_report(two_step_outs())
    assert list(rep.columns) == COLUMNS
    assert list(rep.player_id) == [LCB, RB]
    assert list(rep.frame) == [42, 75]
    assert list(rep.clock) == ["00:04", "00:07"]
    lcb = rep.iloc[0]
    assert lcb.outcome == "exploited" and lcb.exploit_event == "shot"
    assert lcb.exploit_clock == "00:05" and lcb.exploit_after_s == pytest.approx(0.8)
    assert rep.iloc[1].exploit_event == "" and rep.iloc[1].exploit_clock == ""
    assert set(rep.type) <= {"press", "mark", "unknown"}


def test_team_filter_and_empty_report():
    m = two_step_outs()
    assert len(report.step_out_report(m, team_id=HOME)) == 2
    empty = report.step_out_report(m, team_id=AWAY)
    assert empty.empty and list(empty.columns) == COLUMNS
    assert empty.attrs["attrition"][0]["before"] == 2 and empty.attrs["attrition"][0]["after"] == 0


def test_report_does_not_mutate_inputs():
    m = two_step_outs()
    tr, ev = m.tracking.copy(), m.events.copy()
    report.step_out_report(m)
    pd.testing.assert_frame_equal(m.tracking, tr)
    pd.testing.assert_frame_equal(m.events, ev)


def test_cli_report_writes_csv_and_clips(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(report.io, "load_match", lambda mid, data_dir="data": two_step_outs())
    out = tmp_path / "rep.csv"
    assert main(["report", "--match", "999", "-o", str(out), "--clips"]) == 0
    rep = pd.read_csv(out)
    assert len(rep) == 2 and list(rep.columns) == COLUMNS
    gifs = sorted((tmp_path / "rep_clips").glob("*.gif"))
    assert len(gifs) == 2
    assert "2 step-outs" in capsys.readouterr().out


def test_demo_runs_without_data(tmp_path, capsys):
    from defensive_block import demo

    rep = demo.run()
    assert len(rep) >= 2
    assert set(rep.role) >= {"LCB", "RB"}
    assert rep.disrupted.any() and (rep.outcome == "exploited").any()
    out = tmp_path / "demo.csv"
    assert main(["demo", "-o", str(out)]) == 0
    assert len(pd.read_csv(out)) == len(rep)
    assert "synthetic" in capsys.readouterr().out


def test_load_match_keeps_timestamps(tmp_path):
    d = tmp_path / "matches" / "7"
    d.mkdir(parents=True)
    players = [dict(id=1, team_id=10, short_name="A", player_role=dict(acronym="LCB"),
                    playing_time=dict(sequences=[dict(start_frame=0, end_frame=1)]))]
    (d / "7_match.json").write_text(json.dumps(dict(
        players=players, pitch_length=105, pitch_width=68, home_team=dict(id=10, short_name="H"),
        away_team=dict(id=20, short_name="A"), home_team_side=["left_to_right", "right_to_left"])))
    lines = [dict(frame=f, timestamp=ts, period=p, ball_data=dict(x=0, y=0, z=0, is_detected=True), possession={},
                  player_data=[dict(player_id=1, x=-20, y=0, is_detected=True)])
             for f, ts, p in [(0, None, None), (1, "00:00:00.00", 1), (2, "00:45:00.00", 2)]]
    (d / "7_tracking_extrapolated.jsonl").write_text("\n".join(json.dumps(x) for x in lines))
    (d / "7_dynamic_events.csv").write_text("event_id\n")
    (d / "7_phases_of_play.csv").write_text("frame_start\n")
    m = io.load_match(7, tmp_path)
    assert m.clock.loc[1] == 0.0 and m.clock.loc[2] == 2700.0
