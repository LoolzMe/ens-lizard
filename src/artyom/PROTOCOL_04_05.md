# Protocol for notebooks 04 (why one value per scale fails) and 05 (from physical geometry to a scale model)

Written 2026-12-20 02:12. At this point the methods had been developed on Run A, skins 0-5 and the whole real animal with the authors'
parameters unchanged. No tuned result on the real animal, no skin with seed 30 or higher and no patch of the real layout had been run.
Later changes are listed under "Deviations".

## Reference
Our converged 3D solver (and, for tests that modify a mechanism, the thin-layer model checked against it). Diffusion strength
sigma = 0.727: measured on FLAT slabs with the authors' executable, where the exact solution is known. Not fitted to patterns.

## Notebook 04: claims and how each could fail (skins 30-49, 20 new skins, used once)
1. With perfect exchange but the reaction computed from scale averages, at least 5% of scales get the wrong colour on average.
2. With a perfect reaction but exchange computed from scale averages (geometry couplings; couplings fitted to that skin's own exact
   exchange), at least 5% get the wrong colour on average.
3. The one-value model stays above 5% even if its two coupling strengths are tuned on each skin's own answer.
3b. Geometry in the couplings does not help a one-value model: with two strengths calibrated on skins 0-5 (the same way for both), the geometry
   couplings are not better than uniform couplings on the new skins (95% interval of the difference in wrong colours includes zero or favours
   uniform). Added before the freeze, after development skins showed that a tuned one-value model reaches 5-7% wrong.
4. The same geometry with more values per scale converges: wrong colours below 3% at 34 values per scale, and the error decreases at
   every doubling of the number of values.
Refuted if the 95% bootstrap interval over skins contradicts the statement. Each is a one-sample statement, no multiple comparison.

## Notebook 05, part A: reduction from 3D to 2D (skins 30-49, and 20 patches of the real scale layout)
Compared with 3D: plain Fick-Jacobs and diagonal Bradley (both from the authors' 2021 paper), full tensor (wedge form, primary) and its
resummed form. Primary score E_sbs, secondary wrong colours. Paired Wilcoxon test tensor vs diagonal Bradley, two-sided, per set.
Network with 23 and 34 nodes per scale: reported against 3D on the same skins.
Real patches: windows of the animal's layout with its juvenile colours as start; centre and edge heights random as in the paper, summits
displaced up to 0.35 radii, bottom surface not parallel to the top. Windows are taken in a fixed order; the first 3 are for development.

## Notebook 05, part B: the real animal (one lizard, 2439 scales)
- Models: (A) authors' one-value model with their published parameters as base; (B) resolved relief, authors' 3D parameters as base;
  (C) resolved without relief.
- Equal tuning: two factors each, short-range (Du, Dv) and long-range (Dw) diffusion, on the same 7 x 7 grid 2^(-1.5 ... 1.5).
  If a best value lies at the edge of the grid, the grid is extended by the same rule for every model.
- Score: fraction of scales with the wrong adult colour (primary), E_sbs (secondary), for scales at least 2 spacings from the edge.
- Cross-validation: 4 blocks along the animal; tune on 3, predict the 4th. Only held-out predictions are compared.
- Uncertainty: bootstrap over blocks of about 5 x 5 scales (neighbouring scales are not independent).
- Baselines: untuned models, all black, and the best threshold on the juvenile lightness.
- One animal: the result says nothing about variation between animals.

## Deviations
1. **Real animal, grid extended** from 2^(+-1.5) to 2^(+-3) for all three models, as foreseen, because best values lay at the edge
   (first results: one-value 22.0%, relief 23.9%, no relief 22.9% wrong on held-out blocks).
2. **Real animal, finer network for thin fronts.** 5 nodes per spacing are enough at the reference diffusion, but the front width shrinks like
   sqrt(Du). Rule: ceil(5 / sqrt(short-range factor)) nodes per spacing. All settings were recomputed with this rule.

3. **Claim 3 was probably too strong.** On development skins the one-value model tuned on each skin's own answer reaches 5.2% on average (99 settings,
   64 scales). The claim is kept as written and may be refuted; claim 3b is the fair version.
4. **Uncertainty of the 3D reference on real patches** (development patch 0): 11 instead of 6 layers changes E_sbs by 0.1%, a 4-unit instead of a
   6-unit pixel by 2.1%. Reductions are compared with 3D on the same pixels, so this error is common to both.

## Expectations written before opening the new skins and patches
- Full tensor: E_sbs about 1 to 3% on lattice skins, 1 to 5% on real patches, clearly below diagonal Bradley (3 to 8%) and Fick-Jacobs (15 to 20%).
- Claims 1, 2, 3b and 4 hold. Claim 3 is a coin flip.
