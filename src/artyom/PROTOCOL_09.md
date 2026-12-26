# Protocol for notebook 09: is BDF3 with adaptive steps better than the time stepper of the tool?

Written 2026-12-22, before any of the test runs below. The candidate was chosen on development lizards 1 to 3 (numbers at the end).

| | time stepper |
|---|---|
| **tool** | `skin_to_model.simulate`: BDF2, w then u then v with the newest values, 1-day steps for 100 days, then 4-day steps (441 steps) |
| **new** | `time_integrators.run_adaptive`: BDF3 with the same order of the species; step length chosen from an error estimate (tolerance 0.001 of the contrast of the pattern), at most 16 days, or four times the relaxation time of the fastest reaction if that is shorter |

Both use the network with 60 values per scale and the same linear solver settings as in `study_integrators.py`.

## Tests
| | data | passes if |
|---|---|---|
| T1 accuracy | 20 new virtual lizards (test numbers 60 to 79), first start of each kind; reference: BDF3 with steps of at most 1 day | mean time error (colour error) of *new* not larger than that of *tool*: upper end of the 95% interval of the difference new - tool below +0.02 percentage points |
| T2 cost | the same runs | at most half as many linear systems as *tool* for every single run |
| T3 stability | linearised real skins, and all single waves | the longest step used (16 days) is at most half the smallest step at which a decaying disturbance grows |
| T4 against 3D | the 60 test lizards of notebook 08 with stored 3D runs, all six starts | colour error against 3D not worse: upper end of the 95% interval of new - tool below +0.1 percentage points |
| T5 harder conditions | the 20 lizards of T1, juvenile start, with all reactions and diffusion three times faster and three times slower; reference as in T1 with steps three times shorter or longer | mean time error of *new* below 0.2% without changing any setting |

Unit: lizard (mean over its starts). Intervals: bootstrap-t (`evidence.py`). **Decision:** *new* is recommended only if all five pass. All numbers are reported either way.

## Development results (9 problems: lizards 1 to 3, three kinds of start)
| | mean time error | largest | steps | linear systems |
|---|---|---|---|---|
| tool (BDF2, 4 days) | 0.074% | 0.18% | 441 | 1,344 |
| BDF3, 4 days | 0.043% | 0.24% | 441 | 1,341 |
| Crank-Nicolson, 4 days | 0.035% | 0.08% | 441 | 1,344 |
| **BDF3, adaptive, 0.001, at most 16 days** | **0.047%** | **0.10%** | **160** | **481** |
| BDF3, adaptive, 0.003, at most 16 days | 0.074% | 0.13% | 142 | 427 |
| Crank-Nicolson, adaptive, 0.001, at most 16 days | 0.196% | 0.32% | 162 | 485 |
