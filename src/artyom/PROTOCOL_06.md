# Protocol for notebook 06: tests against the results in the two papers

Written 2026-12-22, before any test start (seed 100 or higher), any new lattice skin (seed 50 or higher) or any unused window (23-31) was run.
Papers: **2021** = Fofonjka & Milinkovitch, Nat. Commun. 12:2433 (3D against 2D, its Figures 4 and 5). **2022** = Jahanbakhsh et al., Curr. Biol. 32:5069.

Used for development: bump starts 0 and 1 at hp/h = 5/16, all skins 0-49, windows 0-22. The numbers they gave are listed at the end.
Test cases: bump starts 100-104 and 110, skins 50-55, windows 23-31.

## Words
- Three 3D models of the same bumps. *Public script*: voxels, floor(height) + 1 per column, the rule in the authors' repository. *Rounded*: the same voxels
  with rounded heights. *Smooth 3D*: finite elements up to the same smooth surface that the 2D models use (4 layers).
- *Wrong scale*: a scale whose mean green intensity is on the other side of 0.5 than in 3D. *Colour difference*: mean difference of the green intensity per
  element. Both exactly as in the 2021 paper.
- One *start* is one replicate (264 scales). Intervals are 95% bootstrap intervals over starts (or skins).

## A. Is the numerics right? (verify_numerics.py, check_published.py; no statistics)
| check | passes if |
|---|---|
| A1 authors' two released 3D runs, repeated with our solver | no scale differs, colour difference below 0.5% in every voxel |
| A2 order of convergence in space (manufactured solution, dispersion relation) | at least 1.8 (theory 2) |
| A3 order of convergence in time, our steppers | at least 1.75 (theory 2) |
| A4 growth rate of small waves on the published grid | within 2% of the fastest growth rate |
| A5 symmetry, one zero eigenvalue, conservation, uniform state at rest | rounding level (below 1e-10) for our schemes |
| A6 stability limit of explicit Euler | stable 0.1% below, unstable 0.1% above the predicted limit |
| A7 double instead of mixed precision, 10 times stricter stopping rule, 50 times smaller error tolerance | at most 1% of scales change |
| A8 grid twice as fine in every direction, 2D and 3D | reported as the uncertainty of the reference; differences between models below it are not interpreted |

## B. Figure 4 of the 2021 paper (10 new starts at hp/h = 5/16: seeds 100-104, each from the uniform state with 1% noise and from random colours)
- **H1 The published errors can be reproduced.** Authors' 2D schemes against 3D with the public script (the only documented rule). Holds for a scheme if its
  published value (one start: Fick-Jacobs 6.4%, Bradley 1.5% wrong scales) lies between the smallest and the largest value of our 10 starts. The other two
  3D models are reported next to it.
- **H2 The 3D reference is itself uncertain by as much as the error it measures.** For each of the three pairs of 3D models: holds if the interval of their
  difference (wrong scales) lies above 1.5%, fails if it lies below, otherwise not settled.
- **H3 Our full tensor is at least as accurate as the authors' Bradley scheme.** Both against smooth 3D, wrong scales, paired by start.
  "At least as accurate" if the upper end of the interval of (tensor - Bradley) is below +1 percentage point; "better" only if it is below 0.
- **H4 A network with about 34 values per scale is as accurate as the 2D models.** Same rule, network - Bradley. Networks with 9 and 15 values are reported.
- Controls: a flat layer of the same mean thickness (geometry removed) and 3D from another start (chance level) must be far worse than every model.

## C. All nine thickness ratios, hp/h = 0.06 ... 0.56 (seed 110, both kinds of start, 18 runs)
- **H5** Mean colour difference per element over the nine ratios: published 7.0% (Fick-Jacobs) and 2.2% (Bradley), authors' 3D as reference. The published
  numbers come from one run per ratio. Holds for a scheme if its published value lies in the 95% interval in which a second set of nine single runs would
  fall (from the differences between our two runs per ratio, 9 degrees of freedom). Reference: 3D with the public script. The same table is given against the
  other two 3D models and for our models.

## D. Speed
- **H6** Published: 2D is 10 to 20 times faster than 3D on one graphics card. Holds if our ratio (same stepper, same card) is at least 10.
  Also reported: the same 3D run with the authors' explicit Euler steps, and the network on one CPU core.

## E. Homogeneity error of prisms (2021, Supplementary Figure 1)
- **H7** Below 4% at hp/h = 0.3 for a start with random colours, and rising with hp/h.

## F. Growth (2021, Figure 5)
- **H8** While the skin grows 1.95-fold, the mean stripe width falls and the border curvature rises as published for 20 random starts (-25%, +34%).
  Test: the full tensor model on the 9 unused windows of the real, uneven scale layout (23-31), four starts each. Holds if both mean changes are within a third
  of the published ones (width -17 to -33%, curvature +23 to +45%); "partly" if only one is. Unit of replication: window.
  Comparison: the regular bump lattice of Figure 4 with 10 new starts (seeds 100-109).
  The authors' scanned skin is not public. The number of scales on their patch (700) is taken from the Methods, so this tests the size of the effect only.

## G. Growing skins with the parameters of the 2022 paper (6 new lattice skins, seeds 50-55; the 9 unused windows of the real layout, 23-31)
- **H9** The network with 34 values per scale and 4-day steps stays below the error the 2022 paper calls unavoidable (E_sbs 8.5%, from the unknown skin
  thickness). Holds if the upper end of the interval of its mean E_sbs against 3D is below 8.5%, separately for both sets.
- **H10** Longer steps cost no accuracy: E_sbs of (4-day, second order) - (1-day, first order) has an upper end below +1 percentage point, over all 15 skins.
- E_16D and E_pattern of the 2022 paper, Fick-Jacobs, Bradley and full tensor are reported as well.

## Rules
All models and all ten hypotheses are reported, including failures. The code is frozen before the first test run (runs/paper_test/freeze.json); the runners refuse
to run test cases if a file has changed. No setting is changed after that. Deviations, if any, are reported in the notebook.
Ten hypotheses are tested; H3, H4 and H10 compare models, so their p values (Wilcoxon) are given with a Holm correction.

## What the development runs showed (not part of the test)
Figure 4, 4 starts, scales with the wrong colour:

| model | against 3D, public script | against smooth 3D |
|---|---|---|
| Fick-Jacobs (authors) | 7.9% | 7.2% |
| Bradley (authors) | 1.4% | 2.5% |
| full tensor | 2.3% | 1.8% |
| network, 34 / 15 / 9 values per scale | | 1.7 / 3.0 / 6.2% |
| smooth 3D | 2.2% | |
| 3D with rounded heights | 5.4% | 5.5% |
| flat layer / another start | 29 / 48% | 28 / 48% |

* The authors' own two example runs and the patterns printed in Figure 4 were used to check the solver, so agreement with them is part of A, not of B.
* Skin 30: E_sbs against 3D 0.6% (full tensor), 1.3% (network, 4-day steps), 3.3% (network, 1-day steps), 7.4% (Bradley), 18.2% (Fick-Jacobs).
* Differences between the good models are as small as the uncertainty of the 3D reference, so with 10 starts "not worse" can be shown, "better" probably not.
* Two settings of the network were chosen on these starts: time steps of 1, 4 and 16 units, and a reaction term written as a deviation from the uniform state.
  Without the second one the uniform state is no longer at rest and another pattern is selected (43% of the scales differ).
* Grid twice as fine (6 starts of 39 scales): one start with noise selected another pattern (5 scales), five starts did not change. On the same grid 2D and 3D
  differ in 0 (uniform) and 1 to 2 (random) of 117 scales. Smooth 3D with 4 instead of 6 layers: 0.4% of the scales change, so 4 layers are used.
* The 3D pattern printed in Figure 4, restarted from its scale colours, changes in 5 scales with the public script rule, in 1 with rounded or floored heights and
  in 1 with smooth 3D. Patterns that our solver made with the public rule do not change at all (control). So Figure 4 was probably not made with a layer cut by
  the public rule. On the other hand only that rule and smooth 3D give error levels like the published ones. Hence three references.
* Growth: lattice, 2 starts: width -13%, curvature +21%; windows 0, 1, 2 of the real layout: -19, -17, -12% and +48, +19, +28%.
