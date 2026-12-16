# defensive_block: what happens when a defender steps out of a settled block

## Why this question

On 9 December 2026, in Arsenal v Real Madrid, a centre-back followed his striker deep into the opposition half and nobody filled the space behind him. That was a high press, outside this project's scope, but it raised a question broadcast tracking can answer: in a settled medium or low block, when a back-line defender steps out, is the move disrupted at once, and if not, is the space he leaves exploited?

It is for analysts reviewing defensive structure who want every step-out in a match as a clip list, and for researchers who need step-outs detected reliably from broadcast tracking.

Video: link to be added.

## What the library does

`defensive_block` reads SkillCorner's open broadcast tracking, dynamic events and phases of play (20 A-League 2024/25 matches, data courtesy of SkillCorner), finds back-line step-outs in settled blocks and follows each through a funnel: immediate disruption, then the outcome over five seconds. Prior work detects formations and lines from tracking (Bialkowski et al., 2014; Shaw and Glickman, 2019); this project measures one defender leaving the line.

```python
from defensive_block import io, report
rep = report.step_out_report(io.load_match(1874553, "data"))
```

## Method

Back-line membership comes from listed roles, not depth. Relative depth is a defender's distance from his own goal minus the mean of the other reference-line defenders (wing-backs are measured against it, never part of it). A step-out is a relative depth reaching 4.0 m after being under 1.5 m in the previous 2.0 s, with at least 2.5 m of the player's own forward movement and a camera-detected start. The stepper and adjacent team-mates must be detected in at least 85% of frames around it (the core-visible sample).

Across 20 matches: 884 relative-depth crossings, 322 with forward movement, 229 with a detected start, 191 core visible. On 50 stratified clips labelled from tracking animations, precision was 86.0% (43/50). The detected-start rule was added after seeing those labels, so the 91.9% (34/37) on the clips it keeps is in-sample.

Stage 1: is the step-out disrupted within 1.5 s (the stepper regains the ball or forces it backwards)? Stage 2: within 5 s, is the vacated corridor, frozen at the step-out frame, exploited (the ball or a run enters it, a line-breaking pass, or a shot), held or recycled, or won back?

![Figure 1: a settled-block step-out](figures/fig1_step_out.png)

Figure 1: a centre-back presses; 2.3 s later the ball enters the corridor he left.

## Results

The plan led with cover; cover did not validate, and the role comparison emerged during analysis, then held in every robustness check.

Centre-back step-outs cost more than holding. Against matched moments when nobody stepped out (role, block, ball depth, possession), a centre-back step-out raises exploitation within 5 s from 16.8% to 55.1%, +38.3 points (95% interval +19.5 to +54.4). Choosing those moments without looking ahead gives +24.0 (+5.2 to +41.8). For full-backs and wing-backs, +12.6 points falls to -3.9 (-12.0 to +4.3) under that check.

Centre-backs step out less often (5.6 against 12.2 core-visible step-outs per in-scope player-hour) and none is disrupted within 1.5 s: 0 of 50 (Wilson upper bound 7.1%), against 12.1% (6.4% to 18.4%) for full-backs and wing-backs. Not by hanging back: they step out closer to the ball (median 3.4 m against 5.7 m) and press as often (86.0% against 86.5%), yet disrupt none of those presses (0 of 43, against 17 of 122, 13.9%).

Among non-disrupted step-outs, a centre-back's corridor is exploited in 54.0% of cases against 30.6%, a gap of 23.4 points (6.0 to 39.6). The odds ratio is 2.68 (1.26 to 5.53) controlling for block, and 2.33 (1.21 to 4.80) adding ball depth. The gap appears in low (55.9% against 32.2%) and medium blocks (50.0% against 27.0%).

![Figure 2: the role funnel](figures/fig2_role_funnel.png)

Corridor geometry does not explain it: centre-back corridors are narrower (16.0 m against 24.0 m), yet the ball enters them first in 30.0% of cases against 14.5%, and shots or line-breaking passes follow in 12.0% against 4.0%.

## Robustness

Both role differences hold in all 9 cells of a threshold grid (step-out 3.5 to 5.0 m, forward 2.0 to 3.0 m), 4 camera subsets and 13 leave-one-team-out runs. Intervals use 1,000 match-cluster bootstrap resamples.

## Exploratory: cover

`cover.cover` asks whether team-mates fill the vacated corridor. It did not validate: a static width threshold called every centre-back step-out covered, and agreement on unseen clips was 21 of 29. Simpler measures invert (exploitation 71% when a team-mate occupied the corridor, 33% when nobody did), because defenders fill the corridor when the attack heads there.

## Limits

Broadcast tracking misses off-screen players; results cover the core-visible sample. The baseline is matched on role, block, ball depth and possession only. Labels come from tracking animations, not video; recall is not measured. Results are associations from one league and 20 matches.

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
python -m defensive_block demo        # synthetic match, no download
python scripts/download_data.py
python scripts/run_stepouts.py
python scripts/run_cover.py
python scripts/run_robustness.py
python scripts/run_baseline.py
python scripts/run_baseline.py --variant past_only
python scripts/run_stepout_type.py
python scripts/make_figures.py --pick 2015213:23883:55708
python -m defensive_block report --match 2015213 -o report.csv   # --clips adds GIFs
pytest -q
python scripts/check_submission.py
```

The report lists every step-out in a match with clock, player, type, disruption and outcome, plus optional clips. `notebooks/03_robustness.ipynb` prints every robustness table.

## Open source

Dependencies: numpy, pandas, matplotlib and mplsoccer; pytest and jupyter for development. Data: SkillCorner open data (github.com/SkillCorner/opendata). Next step: a pull request to kloppy so its SkillCorner loader preserves `is_detected`, which the visibility rule needs. Roadmap: the midfield line, lateral shifting and a validated cover measure. MIT licence (`LICENSE.md`).
