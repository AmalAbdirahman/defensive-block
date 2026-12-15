"""README figures on synthetic inputs."""
from __future__ import annotations

import pandas as pd

from conftest import BASE_DEPTH, DM, LCB, build_match, ramp
from test_cover import N, T, so_table


def test_public_api_importable():
    from defensive_block import backline, cover, figures, io, outcomes, robustness, stepouts  # noqa: F401


def test_figure_step_out_writes_png(tmp_path):
    from defensive_block import figures

    m = build_match(N, depth={LCB: ramp(N, 20, T, BASE_DEPTH, 26.0), DM: 35.0},
                    ball_x=ramp(N, T, T + 30, -10.0, -32.0), ball_y=4.0)
    so = so_table(m, LCB).iloc[0].to_dict()
    p = figures.figure_step_out(m, so, tmp_path / "fig1.png", outcome_frame=T + 25, outcome_reason="ball_in_corridor",
                                dpi=40)
    assert p.exists() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_figure_funnel_writes_png(tmp_path):
    from defensive_block import figures

    funnel = pd.DataFrame(dict(role_group=["CB"] * 4 + ["FB", "FB", "WB", "WB"],
                               disrupted=[False] * 4 + [True, False, False, False],
                               outcome=["exploited", "held_or_recycled", "exploited", "won_or_backward",
                                        "won_or_backward", "exploited", "held_or_recycled", "won_or_backward"]))
    boot = pd.DataFrame(dict(stat=["disruption_CB", "disruption_FB/WB", "exploited_CB", "exploited_FB/WB"],
                             estimate=[0.0, 0.25, 0.5, 1 / 3], lo=[0.0, 0.0, 0.2, 0.1], hi=[0.0, 0.5, 0.8, 0.6]))
    res = figures.funnel_results(funnel, boot, note="synthetic")
    assert res["n_stage2"] == {"CB": 4, "FB/WB": 3}
    assert res["wilson_hi"]["CB"] > 0 and res["wilson_hi"]["FB/WB"] is None
    assert abs(sum(res["outcomes"]["CB"].values()) - 1) < 1e-9
    p = figures.figure_funnel(res, tmp_path / "fig2.png", dpi=40)
    assert p.exists() and p.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_wilson_upper_zero_of_fifty():
    from defensive_block import figures

    assert round(figures.wilson_upper(0, 50), 3) == 0.071
