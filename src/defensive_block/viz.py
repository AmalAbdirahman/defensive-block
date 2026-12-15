"""Pitch animations of step-outs for labelling (mplsoccer pitch, Pillow GIF writer bundled with matplotlib)."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.animation import FuncAnimation, PillowWriter  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from .backline import REFERENCE_ROLES, roles_by_frame  # noqa: E402
from .io import BALL_ID, FPS, Match  # noqa: E402

DEFENDING = "#1f5fa8"
ATTACKING = "#c0392b"
STEPPER = "#f1c40f"


def animate_step_out(match: Match, step_out, path, before_s: float = 2.0, after_s: float = 3.0, fps: int = FPS,
                     title: str | None = None, corridor: dict | None = None) -> Path:
    """Write a GIF from t - before_s to t + after_s around one step-out row.

    Filled markers are detected players, hollow markers are extrapolated (not detected). The stepper has a yellow
    ring. The dashed line is the mean x of the stepper's reference-line team-mates in each frame.
    The defending team's own goal is always drawn on the left.
    corridor: optional frozen corridor (y_lo, y_hi, u_max in the defending team's forward coordinate), shaded from
    the goal line to u_max. Only geometry is drawn: no clock stop, no cover verdict.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    t = int(step_out["frame"])
    team = step_out["team_id"]
    pid = step_out["player_id"]
    f0, f1 = t - int(before_s * fps), t + int(after_s * fps)

    rf = roles_by_frame(match)
    rf = rf[(rf.frame >= f0) & (rf.frame <= f1)]
    ball = match.tracking[(match.tracking.player_id == BALL_ID) & match.tracking.frame.between(f0, f1)].set_index("frame")

    # Flip so the defending team's goal is on the left.
    period = int(step_out["period"])
    sides = match.meta["home_team_side"]
    home_dir = sides[0] if period == 1 else sides[-1]
    team_dir = home_dir if team == match.meta["home_team_id"] else ("right_to_left" if home_dir == "left_to_right" else "left_to_right")
    flip = -1.0 if team_dir == "right_to_left" else 1.0

    L, W = match.meta["pitch_length"], match.meta["pitch_width"]
    pitch = Pitch(pitch_type="skillcorner", pitch_length=L, pitch_width=W, pitch_color="#f5f5f0", line_color="#888888")
    fig, ax = pitch.draw(figsize=(9, 6.2))
    fig.subplots_adjust(top=0.9)

    if corridor is not None:
        ya, yb = sorted([corridor["y_lo"] * flip, corridor["y_hi"] * flip])
        ax.fill_between([-L / 2, corridor["u_max"]], ya, yb, color=STEPPER, alpha=0.18, zorder=1, lw=0)
        ax.text(L / 2, -W / 2 - 1.0, "shaded: vacated corridor, frozen at t = 0", fontsize=9, ha="right", va="top")

    frames = list(range(f0, f1 + 1))
    by_frame = {f: g for f, g in rf.groupby("frame")}
    scat_def = ax.scatter([], [], s=110, zorder=3, linewidths=1.6)
    scat_att = ax.scatter([], [], s=110, zorder=3, linewidths=1.6)
    scat_step = ax.scatter([], [], s=330, facecolors="none", edgecolors=STEPPER, linewidths=3, zorder=4)
    scat_ball = ax.scatter([], [], s=45, c="black", zorder=5)
    (ref_line,) = ax.plot([], [], ls="--", c=DEFENDING, lw=1, alpha=0.7, zorder=2)
    clock = ax.text(-L / 2, W / 2 + 1.0, "", fontsize=11, va="bottom")
    ax.set_title(title or f"match {match.match_id}  frame {t}  {step_out.get('role', '')}  {step_out.get('block', '')}",
                 fontsize=11)

    def style(sc, g, colour):
        xy = np.c_[g.x.to_numpy() * flip, g.y.to_numpy() * flip] if len(g) else np.empty((0, 2))
        sc.set_offsets(xy)
        det = g.is_detected.to_numpy() if len(g) else np.array([], bool)
        sc.set_facecolors([colour if d else "none" for d in det])
        sc.set_edgecolors([colour] * len(det))

    def update(f):
        g = by_frame.get(f)
        if g is None:
            g = rf.iloc[0:0]
        d = g[g.team_id == team]
        a = g[g.team_id != team]
        style(scat_def, d, DEFENDING)
        style(scat_att, a, ATTACKING)
        s = d[d.player_id == pid]
        scat_step.set_offsets(np.c_[s.x.to_numpy() * flip, s.y.to_numpy() * flip] if len(s) else np.empty((0, 2)))
        mates = d[d.role.isin(REFERENCE_ROLES) & (d.player_id != pid)]
        if len(mates):
            mx = mates.x.mean() * flip
            ref_line.set_data([mx, mx], [-W / 2, W / 2])
        else:
            ref_line.set_data([], [])
        if f in ball.index and np.isfinite(ball.at[f, "x"]):
            scat_ball.set_offsets([[ball.at[f, "x"] * flip, ball.at[f, "y"] * flip]])
        else:
            scat_ball.set_offsets(np.empty((0, 2)))
        clock.set_text(f"t = {(f - t) / fps:+.1f} s" + ("   << step-out frame" if f == t else ""))
        return scat_def, scat_att, scat_step, scat_ball, ref_line, clock

    anim = FuncAnimation(fig, update, frames=frames, blit=False)
    anim.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    return path
