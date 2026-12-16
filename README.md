# defensive_block: what happens when a defender steps out of a settled block

## Why this question

On 9 December 2026, in Arsenal v Real Madrid, a centre-back followed his striker deep into the opposition half and nobody filled the space behind him. That was a high press, outside this project's scope, but it prompted a question broadcast tracking can answer: in a settled medium or low block, when one back-line defender steps out of the line, is the move disrupted at once, and if not, what happens to the space he leaves?

Video: link to be added.

## What the library does

`defensive_block` reads SkillCorner broadcast tracking, dynamic events and phases of play, finds genuine back-line step-outs in settled blocks, and follows each one through a funnel: immediate disruption, then the outcome over the next five seconds. Results cover what the broadcast camera saw in the 20 public A-League 2024/25 matches.

```python
from defensive_block import io, backline, stepouts, outcomes
m = io.load_match(1874553, "data")
so = stepouts.step_outs(backline.back_line(m))
core = so[so.core_visible]
st1 = outcomes.disruption(core, m.events)
oc = outcomes.outcomes(core, m.tracking, m.events)
```

## Method

Roles come from the match file, not depth, so a stepper is never reassigned to midfield. Relative depth is a defender's distance from his own goal minus the mean of the other reference-line defenders (wing-backs are measured against it, never part of it).

A step-out is a relative depth that reaches 4.0 m after being under 1.5 m within the previous 2.0 s, with at least 2.5 m of the player's own forward movement, so a defender left behind by a dropping line does not count. He must also be camera-detected, not extrapolated, at the movement's start. The stepper and his adjacent team-mates must be detected in at least 85% of frames around the step-out (the core-visible sample).

Across 20 matches: 884 relative-depth crossings, 322 with the forward-movement rule, 229 with a detected start, 191 core visible. On 50 stratified clips labelled from tracking animations, precision was 86.0% for the earlier detector and 91.9% on the 37 clips the final detector keeps. Recall is not measured.

Stage 1: is it disrupted within 1.5 s (the stepper regains the ball or forces it backwards)? Stage 2, for the rest: within 5 s, is the vacated corridor exploited (the ball or a run enters it, a line-breaking pass, or a shot), is the ball held or recycled, or is it won back? The corridor is frozen at the step-out frame.

![Figure 1: a settled-block step-out](figures/fig1_step_out.png)

Figure 1: the stepper's last two seconds, the back line, the frozen corridor and the ball entering it.

## Results

For centre-backs, stepping out costs more than holding. Against matched moments when nobody stepped out (same back lines, matched on role, block, ball depth and possession), a centre-back step-out raises exploitation within 5 s from 16.8% to 55.1%, +38.3 percentage points (95% interval +19.5 to +54.4). Choosing those moments without looking ahead gives a smaller rise, +24.0 points (+5.2 to +41.8). For full-backs and wing-backs the rise (+12.6 points) does not survive that check (minus 3.9, interval minus 12.0 to +4.3).

Centre-backs step out less often than full-backs and wing-backs (5.6 against 12.2 core-visible step-outs per in-scope player-hour), and their step-outs are almost never disrupted: 0 of 50 (Wilson 95% upper bound 7.1%), against 12.1% for full-backs and wing-backs (95% interval 6.4% to 18.4%).

Among the non-disrupted step-outs, a centre-back's corridor is exploited within 5 s in 54.0% of cases, against 30.6% for full-backs and wing-backs. The gap is 23.4 percentage points (95% interval 6.0 to 39.6), an odds ratio of 2.68 (1.26 to 5.53) after controlling for block type. It appears in low blocks (55.9% against 32.2%) and medium blocks (50.0% against 27.0%).

![Figure 2: the role funnel](figures/fig2_role_funnel.png)

Corridor geometry does not explain the gap: centre-back corridors are narrower (16.0 m against 24.0 m on average), yet the first exploiting event is the ball entering the corridor in 30.0% of centre-back cases against 14.5%, and shots or line-breaking passes, which do not depend on the corridor, follow in 12.0% against 4.0%.

## Robustness

Both role differences hold in all 9 cells of a threshold grid (step-out 3.5 to 5.0 m, forward movement 2.0 to 3.0 m), all 4 camera subsets and all 13 leave-one-team-out runs. Intervals use 1,000 match-cluster bootstrap resamples.

## Exploratory: cover

`cover.cover` measures whether team-mates fill the vacated corridor, but it did not validate. A static width threshold classed every centre-back step-out as covered; agreement on unseen labelled clips was 21 of 29. Simpler measures invert: exploitation was 71% when a team-mate occupied the corridor against 33% when nobody did, and 40% against 34% when the gap narrowed. Defenders fill the corridor because the attack is heading there, and the cover clock stops when the ball enters the corridor, which also counts as exploitation. Nine wide centre-backs with no full-back outside them remain open for version 0.2.

## Limits

Broadcast tracking misses off-screen players, so results are bounded by the core-visible sample. The baseline is matched on role, block, ball depth and possession only. Labels come from tracking animations, not video. Recall is not measured. The results are associations, not causes, from one league and 20 matches.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python scripts/download_data.py
python scripts/run_stepouts.py
python scripts/run_cover.py
python scripts/run_robustness.py
python scripts/make_figures.py --pick 2015213:23883:55708
pytest -q
python scripts/check_submission.py
```

`notebooks/03_robustness.ipynb` prints every robustness table.

## Open source

Dependencies: numpy, pandas, matplotlib and mplsoccer; pytest and jupyter for development. A kloppy-compatible loader is the natural next step. Roadmap: the midfield line, lateral shifting and a validated cover measure. Released under the MIT licence (`LICENSE.md`).
