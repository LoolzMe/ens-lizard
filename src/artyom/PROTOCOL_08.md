# Protocol for notebook 08: which 2D method is closest to 3D, over many random starts?

Written 2026-12-22, before any test lizard (set `test`) or any test start on the equal bumps (numbers from 100) was simulated.
Papers: **2021** = Fofonjka & Milinkovitch, Nat. Commun. 12:2433. **2022** = Jahanbakhsh et al., Curr. Biol. 32:5069.

## Question
Is our method closer to the full 3D simulation than the best 2D method of the papers? Criteria set by the user: numerical consistency, and accuracy against 3D, shown with
enough random starts for a statistically sound answer. Speed is not a criterion.

## Methods
| name | what it is | values per scale |
|---|---|---|
| Fick-Jacobs | 2021 paper, the authors' own 2D scheme without slope correction | about 1,000 (every pixel) |
| **Bradley** | 2021 paper, the same scheme with its slope correction: **the best method of the papers** | about 1,000 |
| one value | 2022 paper, one value per scale. Its two coupling strengths are fitted to 3D on the development lizards, which favours it | 1 |
| Bradley FE | the formula of Bradley with our finite elements. Not published; it separates the formula from the programming | about 1,000 |
| **tensor** | ours: full slope correction (a tensor), finite elements | about 1,000 |
| network 30, **60**, 120 | ours: the tensor model reduced to a network with `skin_to_model.py` | about 30 (the default until now), 60, 120 |

**The judge** is the 3D simulation: finite elements, 6 layers, pixels of 6 units, steps of at most 2 days, second order in time (`implicit_rd.py`). All methods get the same
skin, the same window, the same start and the same constants.

## Skins and starts
| | skins | starts |
|---|---|---|
| step 1, `pilot` | 4 pieces of the only public juvenile lizard (neck, back, flank, tail) with random relief. One animal, so no intervals and no tests | its real colours |
| step 2, `test` | 60 virtual lizards, seeds 100 to 159; scale layout, relief and starts are new for every lizard | two starts of each kind per lizard: *juvenile* (brown, light spots with a dark rim), *random colours* (every scale green or black by coin flip), *nearly uniform* (1% noise) |
| step 3, `bumps` | the 2021 paper's own test: 264 equal bumps, constant size, run to rest (its Figure 4) | 80 starts, numbers 100 to 179: 40 with random colours, 40 nearly uniform |

Virtual juveniles have the mean, spread and neighbour correlation of the real one; virtual layouts have its spread of scale areas.

## Measures
- **Colour error**, the measure that decides. Lizards: E_sbs of the 2022 paper, the mean distance between the scale states of a method and of 3D; 100% is the distance between
  green and black. Equal bumps: mean difference of the green intensity per element, as in the 2021 paper.
- **Wrong scales**: share of scales whose colour (green or black) differs from 3D. Reported next to it, without a verdict.

## Numerical checks (step 0; no statistics)
| check | passes if |
|---|---|
| C1 the 3D judge against a different 3D solver (explicit RKL2), all three kinds of start | colour error below 0.1%; nearly uniform below 0.5% |
| C2 a 3D solver written independently from the equations only (finite volumes), on one small piece of skin with 10 scales | converges to the same scale averages |
| C3 order of the reduction error in the steepness of the relief | tensor at least 3.5 (theory 4); reported for Bradley and Fick-Jacobs |
| C4 spreading on a tilted plane, slope in 13 directions | tensor within 0.5% of 3D in every direction; reported for the others |
| C5 diffusion alone keeps the amount of pigment | tensor, network and 3D within 0.001%; reported for the authors' scheme |
| C6 the judge on a grid twice as fine in every direction (3-unit pixels, 11 layers), first 8 test lizards, one start of each kind | reported as the uncertainty of the judge; the tensor must stay closer to 3D than Bradley |
| C7 the network approaches the tensor model | their mean difference falls from 30 to 60 to 120 values per scale |

## Statistics
- **One replicate = one lizard** (its two starts of a kind are averaged first), or one start on the equal bumps. Nothing smaller counts as independent. The equal bumps are one
  single skin, so conclusions from them hold for that skin.
- All methods see the same skin and start, so methods are compared by the **difference within each replicate**: d = colour error of Bradley - colour error of ours.
- **Error bars** are 95% intervals of the mean (bootstrap-t over replicates), each for one comparison. In simulations with errors like ours they cover 94 to 95.5%.
- **Test**: paired sign-flip permutation test, two-sided. Ten comparisons: tensor and network 60, in five groups (three kinds of start on the lizards, two on the equal bumps).
  p values are corrected with Holm's method.
- **Verdict**, the first that applies: *closer to 3D* if corrected p < 0.05 and d > 0; *farther from 3D* if corrected p < 0.05 and d < 0; *as good* if "ours is 0.5 percentage points
  worse" is rejected in the same way (ten tests, Holm); otherwise *not settled*.
- **Number of replicates**: from the spread on 8 development lizards and 10 + 5 development starts, a true difference of 1 point is found in all ten comparisons with a chance of about
  99%, and of 85% if the real spread is 30% larger. Expected on the lizards: 2 to 4 points.

## Hypotheses
| | holds if |
|---|---|
| H1 on realistic, uneven skins our 2D model (tensor) is closer to 3D than the best method of the papers | *closer to 3D* for all three kinds of start |
| H2 so is our network with 60 values per scale | the same |
| H3 on the paper's own equal bumps, tensor and network 60 are not worse than its best method | *closer to 3D* or *as good* for both kinds of start |
| H4 the advantage comes from the formula, not from the programming | tensor against Bradley FE: *closer to 3D* for all three kinds of start (three tests, Holm) |

**Decision about the tool:** the default size of the network in `skin_to_model.py` becomes the smallest of the three that is *closer to 3D* than Bradley for all three kinds of start on
the lizards and at least *as good* on the equal bumps (15 tests, Holm).

## Rules
All methods are reported, whatever the result. The code is frozen before the first test run (`runs/random_lizards/freeze.json`); the programs refuse to run test cases if a file changed.
Deviations are reported in the notebook.

## What the development runs showed (8 virtual lizards, 48 starts; not part of the test)
Colour error in % (wrong scales in %), mean over the lizards:

| | juvenile | random colours | nearly uniform |
|---|---|---|---|
| Fick-Jacobs | 10.5 (6.1) | 11.8 (7.6) | 11.9 (6.7) |
| Bradley | 4.2 (3.1) | 4.1 (2.6) | 3.2 (2.0) |
| Bradley FE | 4.1 (3.1) | 4.0 (2.6) | 3.0 (1.9) |
| tensor | 1.3 (0.8) | 1.0 (0.7) | 1.6 (1.1) |
| network 30 / 60 / 120 | 3.0 / 1.7 / 1.4 | 3.3 / 2.0 / 1.3 | 3.0 / 1.7 / 1.4 |
| one value (all starts together) | 22.7 (9.2) | | |

* Equal bumps, 5 development starts: colour error of Bradley 2.7%, tensor 2.2%, network 60 2.4%. Together with the 10 starts of notebook 06 this suggests a tie, or a small advantage for
  nearly uniform starts. Hence H3 only asks for "not worse".
* The code was checked by three independent reviews before the freeze. Corrections that came out of them: (1) the authors' 2D scheme had its walls half a pixel outside the window of the 3D
  runs, which made its colour error 0.4 points too large; its walls now mirror the values, so all models have the same window. (2) The two kinds of start on the equal bumps are compared
  separately. (3) Intervals from the bootstrap-t instead of the BCa bootstrap, which covered only 93%. (4) The verdict *as good* is corrected for ten comparisons as well.
  (5) The one-value model takes steps of 1/4 day.
* C1, C4 and C5 were run before the freeze: they are checks of the numerics, not tests. C3 is a result of notebook 05.

