# Protocol for notebook 07: may skin_to_model.py use time steps of 4 days?

Written 2026-12-22, before any of the test skins below was simulated. Code: `skin_to_model.py` (the tool), `test_time_steps.py` (the tests).

## The four ways of stepping in time that are compared
| name | what it does | steps |
|---|---|---|
| old | the tool until now: first order, equal steps of 1 day | 1,468 |
| plain | the stepper of notebook 06: second order, equal steps of 4 days, all production terms from the two previous steps | 367 |
| ordered | second order, equal steps of 4 days, w, u and v solved one after the other with the newest values | 367 |
| **new** | the same, and steps of 1 day during the first 100 days, then 4 days. This is now in the tool | 441 |

*Time error* of a run: its distance to the same network with steps 8 times shorter (`new` with 1/8-day steps for 100 days, then 1/2 day). Measures as in the 2022 paper: share of scales with
the wrong colour, and E_sbs.

## Test skins (none was used before)
| set | skins | start |
|---|---|---|
| juvenile | 20 lattice skins (height seeds 56-75), 20 windows of the real layout with new heights (seeds 100-119) | the juvenile pattern |
| shuffled | 10 + 10 (seeds 76-85, 120-129) | the same colours, dealt out to the scales at random |
| uniform | 10 + 10 (seeds 86-95, 130-139) | uniform state with 1% noise, the hardest case (notebook 06, section 11) |
| fast | 5 + 5 (seeds 96-100, 140-144) | juvenile pattern, reactions and diffusion three times faster; tests the rule that shortens the steps |
| 3D | the 15 skins of notebook 06 with stored 3D runs, and 10 new 3D runs (first five lattice skins and first five windows of `juvenile`) | juvenile |

The windows themselves (layout and juvenile pattern) were used before, only their heights are new. All lattice skins share one start pattern.

## Rules, fixed before the test
Intervals are 95% bootstrap intervals of the mean over skins.

| | passes if |
|---|---|
| R1 stability, from the equations | no wave that should decay grows, in none of the 8 combinations of open and limited production, for steps up to 8 days (twice the step used); growth-rate error at 4 days smaller than that of the old 1-day steps |
| R2 order of convergence on real skins | at least 1.75 (theory 2) |
| R3 time error, juvenile starts | upper end of E_sbs below 0.3%, of wrong scales below 0.5%. This is small against the error of the network itself (E_sbs 2 to 3% against 3D) |
| R4 time error, harder starts | shuffled: as R3. Uniform: both upper ends below 1%. In both sets smaller than the error of the old steps |
| R5 against 3D | E_sbs(new) - E_sbs(old), paired by skin: upper end below +0.5 points ("not worse"). "Better" only if it is below 0 |
| R6 speed | at least 2 times faster than the old steps on one CPU core of a quiet computer |
| R7 faster reactions | time error of `fast` with an upper end of E_sbs below 0.5% |

**Decision:** the new steps stay in the tool only if all seven rules pass. All four ways of stepping are reported, whatever the result.
R1 and R2 are checks of the numerics. They were run on used-up skins before this protocol was finished (numbers below), so they are not blind.

## What the development runs showed (used-up skins, not part of the test)
Time error, E_sbs in % (scales with the wrong colour in %):

| | 16 skins, juvenile | 12 skins, shuffled | 12 skins, nearly uniform |
|---|---|---|---|
| old | 1.42 (1.1) | 1.48 (1.0) | 7.1 (4.9) |
| plain, 4 days | 0.93 (0.5) | 1.12 (0.8) | 13.2 (10.6) |
| plain, 1 day until day 100, then 4 | 0.22 (0.1) | 0.17 (0.1) | 5.3 (3.9) |
| ordered, 4 days | 0.38 (0.1) | 0.20 (0) | 3.9 (2.9) |
| new | 0.08 (0) | 0.04 (0) | 0.23 (0.1) |

* Reference for the first two columns: `plain` with steps of 1/8 and 1/4 day; for the last one `ordered` with 1/4 day. For juvenile starts both agree to 0.01%.
* So the 4-day steps of notebook 06 were better than the old steps for juvenile starts, but worse for nearly uniform ones. That is why the plain version was not simply copied.
* Why: at the scale of the pattern w adjusts in 0.7 days, much faster than one step. The start pattern is not adjusted, and the plain stepper carries the old w into later steps.
* Stability: a wave that should decay grows from 11 days (plain) and 29 days (old), never up to 60 days (new). Growth-rate error of the pattern: -8.5% (old, 1 day), -5.4% (plain, 4 days),
  -2.6% (new, 4 days).
* Order of convergence on three skins: old 0.93, plain 1.12, ordered 1.79, new 2.01.
* The judge: the stepper of the 3D runs (RKL2, 4 days) has a time error of 0.02% (six skins, 2D model).
* The length of the first phase, 100 days, is 5.8 times the slowest relaxation time of the reactions (17 days). It was chosen once and not tuned.
