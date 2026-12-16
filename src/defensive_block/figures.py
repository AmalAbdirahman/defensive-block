"""README figures: Figure 1, one step-out on a pitch; Figure 2, the role funnel."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from mplsoccer import Pitch  # noqa: E402

from .backline import BACK_LINE_ROLES, REFERENCE_ROLES  # noqa: E402
from .cover import vacated_corridor  # noqa: E402
from .io import BALL_ID, FPS, Match  # noqa: E402

# Validated categorical pair (dataviz reference palette, slots 1 and 2) plus neutral and text inks.
BLUE, ORANGE, GREY = "#257de0", "#f47230", "#b8b8b8"
INK, INK_2, SURFACE = "#191919", "#666666", "#ffffff"
HALO = [pe.withStroke(linewidth=3.5, foreground=SURFACE)]
OUTCOME_LABEL = {"ball_in_corridor": "ball enters corridor", "run_into_corridor": "run into corridor",
                 "shot": "shot", "last_line_break_pass": "line-breaking pass"}


def _flip(match: Match, step_out) -> float:
    """+1 when the defending team attacks left to right in that period, so its own goal is drawn on the left."""
    return 1.0 if step_out["attack_dir"] == "left_to_right" else -1.0


def figure_step_out(match: Match, step_out, path, outcome_frame: float | None = None,
                    outcome_reason: str | None = None, before_s: float = 2.0, title: str | None = None,
                    dpi: int = 200) -> Path:
    """Figure 1: one step-out at t, own goal on the left.

    Draws the frozen vacated corridor (shaded), the reference line at t (dashed), the stepper's path over
    [t - before_s, t], every player at t (defenders blue, attackers orange, hollow = not detected), back-line
    role labels, and, when outcome_frame is given, the ball's path from t to the outcome with the outcome marked.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tr = match.tracking
    t, team, pid = int(step_out["frame"]), step_out["team_id"], step_out["player_id"]
    s = _flip(match, step_out)
    f0 = t - int(round(before_s * FPS))
    f1 = int(outcome_frame) if outcome_frame is not None and np.isfinite(outcome_frame) else t
    L, W = match.meta["pitch_length"], match.meta["pitch_width"]

    at = tr[tr.frame == t]
    corr = vacated_corridor(step_out, at, pitch_width=W)
    players = at[at.player_id != BALL_ID]
    mine = players[players.team_id == team]
    theirs = players[players.team_id != team]

    pitch = Pitch(pitch_type="skillcorner", pitch_length=L, pitch_width=W, pitch_color=SURFACE,
                  line_color="#9a9a9a", linewidth=1)
    fig, ax = pitch.draw(figsize=(8, 6.4))
    ax.set_xlim(-L / 2 - 2, 11)  # past the centre circle (radius 9.15 m)

    # Frozen corridor: own goal line to the reference line + tolerance, between its lateral edges.
    ya, yb = sorted([corr["y_lo"] * s, corr["y_hi"] * s])
    ax.fill_between([-L / 2, corr["u_max"]], ya, yb, color=BLUE, alpha=0.13, lw=0, zorder=1)
    ax.plot([-L / 2, corr["u_max"], corr["u_max"], -L / 2], [ya, ya, yb, yb], color=BLUE, lw=1.2, alpha=0.6, zorder=1)
    # Label just below the corridor, inside the penalty box, clear of the box lines and the arc.
    ax.text(-L / 2 + 1, ya - 0.8, "vacated corridor", color=INK_2, fontsize=9, va="top", zorder=6,
            path_effects=HALO)

    # Reference line at t (stepper excluded).
    ax.plot([corr["line_u"]] * 2, [-W / 2, W / 2], ls="--", color=INK_2, lw=1.2, zorder=2)
    ax.text(corr["line_u"] - 0.6, W / 2 - 1, "back line at t", color=INK_2, fontsize=8.5, ha="right", va="top")

    # Stepper's path over the build-up.
    p = tr[(tr.player_id == pid) & tr.frame.between(f0, t)].sort_values("frame")
    ax.plot(p.x * s, p.y * s, color=BLUE, lw=2.5, zorder=3, solid_capstyle="round")

    # Ball path from t to the outcome.
    if f1 > t:
        b = tr[(tr.player_id == BALL_ID) & tr.frame.between(t, f1)].sort_values("frame")
        ax.plot(b.x * s, b.y * s, color=INK, lw=1.4, ls=(0, (2, 2)), zorder=4)
        end = b.iloc[-1]
        ax.scatter([end.x * s], [end.y * s], marker="*", s=260, color=INK, edgecolors=SURFACE, lw=1, zorder=7)
        label = OUTCOME_LABEL.get(outcome_reason, outcome_reason or "outcome")
        # Callout in open space below the corridor, clear of the centre circle and the ball path.
        ax.annotate(f"{label}, +{(f1 - t) / FPS:.1f} s", (end.x * s, end.y * s), xytext=(8, -60),
                    textcoords="offset points", ha="left", va="top", fontsize=9, color=INK, zorder=8,
                    path_effects=HALO, arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8, shrinkB=7))

    def dots(g, colour, size=95):
        det = g.is_detected.to_numpy(bool)
        ax.scatter(g.x * s, g.y * s, s=size, facecolors=[colour if d else SURFACE for d in det],
                   edgecolors=colour, linewidths=1.6, zorder=5)

    dots(mine[mine.player_id != pid], BLUE)
    dots(theirs, ORANGE)
    st = mine[mine.player_id == pid]
    dots(st, BLUE, size=170)
    ax.scatter(st.x * s, st.y * s, s=420, facecolors="none", edgecolors=INK, linewidths=1.6, zorder=6)
    ball = at[at.player_id == BALL_ID]
    if len(ball):
        ax.scatter(ball.x * s, ball.y * s, s=40, color=INK, zorder=7)

    for r in mine[mine.role.isin(BACK_LINE_ROLES)].itertuples():
        bold = r.player_id == pid
        ax.annotate(r.role + (" (stepper)" if bold else ""), (r.x * s, r.y * s),
                    xytext=(0, 11) if not bold else (-8, 17), textcoords="offset points",
                    ha="center" if not bold else "right", fontsize=8.5 if not bold else 9.5,
                    fontweight="bold" if bold else "normal", color=INK, zorder=8, path_effects=HALO)

    kind = step_out.get("type")
    kind = f" ({kind})" if isinstance(kind, str) and kind in ("press", "mark") else ""
    ax.set_title(title or f"{step_out['role']} step-out{kind}, {str(step_out.get('block', '')).replace('_', ' ')}",
                 fontsize=12, color=INK, loc="left")
    ax.text(-L / 2, -W / 2 - 1.5, "blue: defending team (solid line: stepper's last 2 s)   orange: attackers\n"
            "hollow: not detected   dotted: ball after t   star: outcome\n"
            "shaded: corridor frozen at t, runs to the goal line; an entry anywhere in it counts",
            fontsize=7.5, color=INK_2, va="top",
            linespacing=1.4)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def figure_funnel(results: dict, path, dpi: int = 200) -> Path:
    """Figure 2: the role funnel, two panels.

    results: {"groups": ["CB", "FB/WB"], "n": {g: int}, "n_stage2": {g: int},
              "disruption": {g: (estimate, lo, hi)}, "wilson_hi": {g: float or None},
              "outcomes": {g: {"exploited": share, "held_or_recycled": share, "won_or_backward": share}},
              "exploited_ci": {g: (lo, hi)}, "note": str}
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    groups = results["groups"]
    x = np.arange(len(groups))
    plt.rcParams.update({"font.size": 11, "axes.edgecolor": INK_2, "axes.labelcolor": INK, "xtick.color": INK,
                         "ytick.color": INK_2})
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(10, 4.8), gridspec_kw=dict(width_ratios=[1, 1.35], wspace=0.35))

    for ax in (a1, a2):
        ax.spines[["top", "right"]].set_visible(False)
        ax.yaxis.grid(True, color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
        ax.set_ylim(0, 1)
        ax.set_yticks(np.linspace(0, 1, 6), [f"{v:.0%}" for v in np.linspace(0, 1, 6)])
        ax.set_xticks(x, [f"{g}\nn = {results['n' if ax is a1 else 'n_stage2'][g]}" for g in groups])

    # Panel 1: disruption within 1.5 s.
    est = np.array([results["disruption"][g][0] for g in groups])
    lo = np.array([results["disruption"][g][1] for g in groups])
    hi = np.array([results["disruption"][g][2] for g in groups])
    a1.bar(x, est, width=0.5, color=BLUE, zorder=2)
    a1.errorbar(x, est, yerr=[est - lo, hi - est], fmt="none", ecolor=INK, capsize=5, lw=1.4, zorder=3)
    for i, g in enumerate(groups):
        top = hi[i]
        wh = (results.get("wilson_hi") or {}).get(g)
        if wh is not None:
            a1.plot([i - 0.18, i + 0.18], [wh, wh], color=INK, lw=1.4, ls=(0, (2, 1.5)), zorder=3)
            a1.text(i, wh + 0.03, f"{est[i]:.1%}\n(Wilson \u2264 {wh:.1%})", ha="center", va="bottom", fontsize=9.5, color=INK)
        else:
            a1.text(i, top + 0.03, f"{est[i]:.1%}", ha="center", va="bottom", fontsize=10, color=INK)
    a1.set_xlim(-0.65, len(groups) - 0.35)
    a1.set_ylim(0, 0.4)
    a1.set_yticks(np.linspace(0, 0.4, 5), [f"{v:.0%}" for v in np.linspace(0, 0.4, 5)])
    a1.set_title("Stage 1: disrupted within 1.5 s", loc="left", fontsize=12, color=INK)

    # Panel 2: 5 s outcome among the non-disrupted, stacked, exploited at the base.
    order = [("exploited", ORANGE, "exploited"), ("held_or_recycled", GREY, "held or recycled"),
             ("won_or_backward", BLUE, "won or forced back")]
    bottom = np.zeros(len(groups))
    for key, colour, label in order:
        v = np.array([results["outcomes"][g][key] for g in groups])
        a2.bar(x, v, bottom=bottom, width=0.5, color=colour, edgecolor=SURFACE, linewidth=2, label=label, zorder=2)
        for i in range(len(groups)):
            if v[i] >= 0.07:
                # Exploited: centred in the open orange space below the lower interval cap.
                yl = results["exploited_ci"][groups[i]][0] / 2 if key == "exploited" else bottom[i] + v[i] / 2
                a2.text(x[i], yl, f"{v[i]:.1%}", ha="center", va="center", fontsize=10,
                        color=INK if key != "won_or_backward" else SURFACE, zorder=4)
        bottom += v
    ex = np.array([results["outcomes"][g]["exploited"] for g in groups])
    elo = np.array([results["exploited_ci"][g][0] for g in groups])
    ehi = np.array([results["exploited_ci"][g][1] for g in groups])
    a2.errorbar(x - 0.1, ex, yerr=[ex - elo, ehi - ex], fmt="none", ecolor=INK, capsize=5, lw=1.4, zorder=5)
    a2.set_title("Stage 2: outcome within 5 s (not disrupted)", loc="left", fontsize=12, color=INK)
    a2.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, fontsize=10)

    if results.get("note"):
        fig.text(0.01, -0.04, results["note"], fontsize=9, color=INK_2, ha="left", va="top", wrap=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight", facecolor=SURFACE)
    plt.close(fig)
    return path


def wilson_upper(k: int, n: int, z: float = 1.96) -> float:
    """Upper end of the Wilson 95% interval for k successes in n."""
    if n == 0:
        return float("nan")
    p = k / n
    d = 1 + z * z / n
    return (p + z * z / (2 * n) + z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n))) / d


def funnel_results(funnel: pd.DataFrame, bootstrap: pd.DataFrame, note: str = "") -> dict:
    """Assemble figure_funnel's input from the core funnel rows (outputs/funnel.csv) and the match-cluster bootstrap
    (outputs/robustness/bootstrap.csv). The only new number is the Wilson upper bound for a zero count, used where
    the bootstrap interval is degenerate."""
    f = funnel.assign(grp=funnel.role_group.where(funnel.role_group == "CB", "FB/WB"),
                      dis=funnel.disrupted.astype(str).str.lower().isin({"true", "1"}))
    b = bootstrap.set_index("stat")
    groups = ["CB", "FB/WB"]
    out = dict(groups=groups, n={}, n_stage2={}, disruption={}, wilson_hi={}, outcomes={}, exploited_ci={}, note=note)
    for g in groups:
        x = f[f.grp == g]
        s2 = x[~x.dis]
        k = int(x.dis.sum())
        out["n"][g], out["n_stage2"][g] = len(x), len(s2)
        r = b.loc[f"disruption_{g}"]
        out["disruption"][g] = (float(r.estimate), float(r.lo), float(r.hi))
        out["wilson_hi"][g] = wilson_upper(k, len(x)) if k == 0 else None
        out["outcomes"][g] = {o: float((s2.outcome == o).mean())
                              for o in ("exploited", "held_or_recycled", "won_or_backward")}
        e = b.loc[f"exploited_{g}"]
        out["exploited_ci"][g] = (float(e.lo), float(e.hi))
    return out
