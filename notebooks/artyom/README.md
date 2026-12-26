# From 3D skin to a small 2D model: the steps

**Goal.** Replace the 3D simulation of lizard skin by a 2D model, and lose as little accuracy as possible.

**Result.** It works. A 2D model with about 60 values per scale, computed from the shape of the skin, stays 1.5 to 2.0% away from the 3D simulation (colour error, 60 computer-made lizards). The best 2D method of the papers stays 3.0 to 3.9% away, a model with one value per scale 21 to 28%.

- [Where this overlaps with Vlad's work](#where-this-overlaps-with-vlads-work)
- [The steps](#the-steps): [1 no scales](#step-1-2d-without-scales) · [2 grid](#step-2-does-the-grid-matter) · [3 3D grid](#step-3-3d-on-a-regular-grid) · [4 authors' grid](#step-4-the-authors-curved-3d-grid) · [5 one value per scale](#step-5-one-value-per-scale-and-why-it-fails) · [6 geometry-informed 2D](#step-6-2d-model-computed-from-the-geometry) · [7 the test](#step-7-the-test-60-lizards) · [8 numerics](#step-8-numerical-analysis)
- [Limits](#limits) · [Files and how to run them](#files-and-how-to-run-them)

---

## Where this overlaps with Vlad's work

Compared with `main` at commit `640af17` (26 December 2026): the code, the notebooks and the report.

> [!IMPORTANT]
> **There are three real overlaps:**
> 1. **The same 3D model**, with the same parameters (2021 paper).
> 2. **The same experiment**: how thin must the skin between two scales be, so that every scale gets one colour?
> 3. **The same reduction step**: from 3D to a 2D model with one value per scale. **This is the most important one**, because the two projects continue from it in different directions.

| Topic | Vlad | Artem | Overlap |
|---|---|---|---|
| 3D simulation, 2021 parameters | own solver, regular grid, explicit Euler (`01`) | own solvers, regular and smooth grid, larger time steps (`06`) | 🟠 **same model** |
| Natural stripe width on flat skin | 86.2 units, growth rate 0.005522 | 86.3 units, growth rate 0.005522 (`00c`) | 🟠 **same result, found independently** |
| Skin thickness between scales, `hp/h` | sweep from 0.1 to 1.0 (`01`) | sweep from 0.1 to 0.9 (`06`, section 7) | 🟠 **same experiment, different numbers** |
| 3D → one value per scale | coupling from the 3D diffusion spectrum, regular hexagons (`01b`) | coupling from the geometry, uneven scales (`02` to `04`) | 🟠 **same idea, different test** |
| Stability of the time steps | limit of explicit Euler in 3D and on the scale lattice | limits of explicit and implicit methods (`06`, `09`) | 🟡 same tools |
| 3D → several values per scale | – | `05` to `08` | ⚪ only Artem |
| Uneven, growing skin; the authors' own 3D program | – | `01` to `09` | ⚪ only Artem |
| Cellular automaton, green chains, percolation | `02` | – | ⚪ only Vlad |
| Ising model, detailed balance | `03` | – | ⚪ only Vlad |

**How far is Vlad's part?** It is a complete chain with a written report: 3D → one value per scale → cellular automaton → Ising model. Still open: the introduction of the report, and the comparison of the two 3D solvers (`notebooks/shared/compare_solvers.ipynb`), which has no stored results.

### Overlap 2: the same experiment

![Homogeneity error against border thickness, three sources](../../figures/artyom/00_overlap_border_thickness.png)

All three curves agree that thinner borders give scales with one colour. Below `hp/h` = 0.6 Vlad's values are lower: at 0.3 they are 1.2%, Artem's 4.2%, and the paper's 3.2%.

One difference in the setup is known: Vlad's scales are 28.8 units apart, the authors' example (used here) has 20. Whether this explains the gap has not been tested. Vlad's points from 0.6 upwards and Artem's at 0.7 and 0.9 were still changing slowly when the runs were stopped. (Data: [`border_thickness_three_sources.csv`](../../data/artyom/border_thickness_three_sources.csv).)

### Overlap 3: one value per scale

The two results do not contradict each other, because they answer different questions.

- **Vlad:** does the model make the right *kind* of pattern? On regular hexagons with very thin borders (`hp/h` = 0.1), yes: the neighbour counts and correlations fit.
- **Artem:** does *each scale* get the same colour as in 3D? On uneven skin, no: 8 to 12% of the scales get the wrong colour.

Vlad's own numbers show the reason. One value per scale needs fast mixing inside a scale. At `hp/h` = 0.1, mixing inside a scale is 6.9 times faster than exchange between scales; at 0.3 it is only 3.3 times faster.

### To settle together

1. **Border sweep:** repeat one run with the same scale distance in both solvers.
2. **Effective diffusion:** the reduction in `01b` gives 3.31e-4 at `hp/h` = 0.1, equal to the 2017 value of 3.30e-4. This holds for scales 28.8 units apart. For scales 20 units apart (everything shrunk by the same factor) the same function gives 6.86e-4. The report already says that the match depends on the geometry; which distance belongs to the 2017 value should be checked.
3. **Uniform start:** `u0, v0, w0` in `src/shared/parameters.py` are (3.305, 3.390, 3.188). The exact uniform steady state of these equations is (3.476, 3.049, 3.402). The difference should fade in the simulation, but the growth analysis assumes the exact state.
4. **Comparing the solvers:** `compare_solvers.ipynb` writes made-up fields to `vlad_hp03.npz` and `artyom_hp03.npz` when one of the two is missing. This would overwrite a real result. Artem's file has not been made yet.

---

## The steps

The steps follow the logic of the project, not always the dates: the regular 3D grid (step 3) was programmed after the authors' curved grid (step 4).

| Words used below | Meaning |
|---|---|
| **colour error** | mean difference from the 3D simulation, averaged over the scales; 100% is the difference between green and black (`E_sbs` in the 2022 paper) |
| **wrong scales** | share of scales that end green instead of black, or the other way round |
| **2021 paper** | Fofonjka & Milinkovitch, Nat. Commun. 12:2433 |
| **2022 paper** | Jahanbakhsh & Milinkovitch, Curr. Biol. 32:5069 |

### Step 1: 2D without scales

**Question:** do the equations alone make a pattern? The skin is flat and has the same thickness everywhere, so 3D reduces to 2D.

**Answer:** yes. Tiny noise grows into green and black stripes. But the stripes ignore scales, because there are none.

![Pattern on flat skin](../../figures/artyom/01_2D_larger_skin.png)

Notebooks: [`00a`](00a_2D_without_scales.ipynb) (first version), [`00b`](00b_2D_without_scales_GPU.ipynb) (graphics card, larger skin; its tests of grid and skin size are written, but no results are stored).

### Step 2: does the grid matter?

**Question:** a computer needs a grid. Does a square grid push the stripes in certain directions? Would hexagons be better?

**Answer:** hardly. From the same start, both grids give the same colour in 99.7% of the cells. The effect of the square grid is about 1,000 times smaller than the effect of another random start. The square grid is good enough for flat skin.

![Square and hexagonal grid from the same start](../../figures/artyom/02_does_the_grid_matter.png)

Notebook: [`00c`](00c_square_or_hexagonal_grid.ipynb).

### Step 3: 3D on a regular grid

**Question:** what changes when the skin has thick scales and thin borders?

**Answer:** the pattern follows the scales. Our solver repeats the two example runs of the 2021 paper: no scale ends with another colour, and the largest difference is 0.4%, the rounding of their files.

![Authors' files, our solver, and the difference](../../figures/artyom/03_voxels_against_authors_runs.png)

A regular grid turns smooth scales into stairs. At the border thickness of the paper's test, 10% too much pigment flows through a bump:

![Extra flow through a layer made of cubes](../../figures/artyom/03_voxels_are_too_open.png)

Notebook: [`06`](06_tests_against_the_papers.ipynb), sections 2.4, 4 and 7. 🟠 This step overlaps with Vlad's `01`.

### Step 4: the authors' curved 3D grid

**Question:** can we use the authors' own 3D program as the judge? Its grid follows the curved skin.

![Skin surface, section through the curved grid, start](../../figures/artyom/04_authors_curved_grid.png)

**Answer:** it runs, and it shows that uneven scale heights change some colours (white circles):

![Patterns on equal and on uneven scales](../../figures/artyom/04_authors_3D_patterns.png)

But it is not used as the judge. On slopes, where the exact answer is known, it spreads pigment too fast, and more layers make it worse (left picture). The program comes without source code, so **the authors should be asked before this is called an error.** All later tests use our own 3D solver, which stays within 0.5% of the exact answer.

![Check on slopes with exact answers](../../figures/artyom/04_check_on_slopes.png)

Notebooks: [`01`](01_reference_3D_curvilinear.ipynb), [`03`](03_model_comparison.ipynb) (section 2), [`05`](05_physical_geometry_to_scale_model.ipynb) (section 2).

### Step 5: one value per scale, and why it fails

**First idea:** give every scale one value, and compute the exchange between two scales from the shape of the skin.

**It fails.** The border between green and black often cuts through a scale, so one value cannot describe it:

![The colour border cuts through scales](../../figures/artyom/05_scales_have_two_colours.png)

Two things go wrong, each on its own: the reactions computed from the average (A), and the exchange computed from the average (B). Even exchange values fitted to the true exchange do not help.

![Each simplification alone](../../figures/artyom/05_one_value_per_scale_fails.png)

The geometry itself is fine. With more values per scale, the error falls as theory predicts (green line):

![Error against values per scale](../../figures/artyom/05_more_values_per_scale.png)

Notebooks: [`02`](02_reduced_models.ipynb), [`02b`](02b_why_model_g_is_weak.ipynb), [`02c`](02c_conductances_and_thin_layer.ipynb), [`03`](03_model_comparison.ipynb), [`04`](04_why_one_value_per_scale_fails.ipynb). The first ones contain wrong intermediate conclusions; correction boxes at the top say which. 🟠 This step overlaps with Vlad's `01b`.

### Step 6: 2D model computed from the geometry

This is the final method. It has no fitted number.

1. **3D → 2D.** The skin is thin, so the values are averaged over its thickness. Pigment on a slope has a longer way to go. The papers correct this along x and along y separately. We use the full correction for every direction.
2. **2D → network.** Every scale gets about 60 values instead of about 1,000 pixels. The exchange between them is calculated from the shape of the skin, pixel by pixel.

![Why the full correction matters: a diagonal slope](../../figures/artyom/06_slopes_correction.png)

On a slope that runs diagonally to the grid (45° in picture A), the paper's best method spreads pigment too fast. Ours follows 3D in every direction.

![From the surface to the adult pattern](../../figures/artyom/06_from_surface_to_pattern.png)

Notebook: [`05`](05_physical_geometry_to_scale_model.ipynb), sections 3 to 6. Program: [`skin_to_model.py`](../../src/artyom/skin_to_model.py).

### Step 7: the test, 60 lizards

60 computer-made lizards, each with its own scales and relief, and six random starts each: 360 simulations in 3D. The rules were written down before the test ([protocol](../../src/artyom/PROTOCOL_08.md)).

| Colour error against 3D (wrong scales) | juvenile spots | random colours | nearly uniform |
|---|---|---|---|
| One value per scale (2022 paper, fitted to 3D) | 23.0% (10.2%) | 27.6% (12.0%) | 20.5% (8.4%) |
| No slope correction (Fick–Jacobs, 2021 paper) | 12.2% (7.4%) | 10.9% (6.6%) | 12.1% (7.6%) |
| Best method of the papers (Bradley, 2021 paper) | 3.3% (2.0%) | 3.9% (2.6%) | 3.0% (2.1%) |
| **Ours, 60 values per scale** | **1.5% (0.8%)** | **2.0% (1.3%)** | **1.5% (0.9%)** |
| **Ours, every pixel** | **1.2% (0.7%)** | **1.3% (0.8%)** | **1.0% (0.6%)** |

![Error of every lizard](../../figures/artyom/07_errors_60_lizards.png)

Ours is closer to 3D on 59 or 60 of the 60 lizards, for every kind of start (p < 0.001). Typical cases, with wrong scales in red:

![Typical lizards](../../figures/artyom/07_typical_lizards.png)

**On equal bumps, the paper's own test, the winner depends on the 3D judge.** Against smooth 3D, ours is closer (picture below). Against the authors' 3D layer it is not: equal for random colours, and Bradley is closer for nearly uniform starts (10 starts each).

![Differences with 95% intervals](../../figures/artyom/07_difference_with_intervals.png)

Notebooks: [`06`](06_tests_against_the_papers.ipynb) (results of the papers repeated; some published numbers were not reached), [`08`](08_closest_to_3D.ipynb) (the test). Data: [`random_lizards_errors.csv`](../../data/artyom/random_lizards_errors.csv).

### Step 8: numerical analysis

- **The errors shrink as theory says:** order 1.9 in time and 2.0 in space.
- **The time steps are safe:** the program uses steps of up to 4 days and becomes unstable only from 89 days.
- **There is a better time method** (BDF3 with adaptive steps): about a third of the work at the same accuracy. It is tested on 20 new lizards, but `skin_to_model.py` does not use it yet.

Stability: a method is safe as long as its line stays at or below 1. The blue area marks the steps we take.

![Stability of the time methods](../../figures/artyom/08_stability.png)

Accuracy: the error of ten methods against step length (A) and against cost (B).

![Ten time methods compared](../../figures/artyom/08_integrators.png)

Notebooks: [`07`](07_four_day_steps.ipynb) (4-day steps), [`09`](09_numerical_analysis.ipynb) (convergence, stability, ten methods).

---

## Limits

- **The relief is made by the computer.** No measured relief of a lizard has been published.
- **The advantage needs uneven skin.** On equal bumps it is smaller and depends on the 3D judge.
- **Closer to 3D does not mean closer to the real animal.** For the one real lizard with public data, one value per scale and the finer models are about equally good: after fitting, 22 to 23% of the scales are wrong with each ([`05`](05_physical_geometry_to_scale_model.ipynb), section 7).

## Files and how to run them

| Place | Content |
|---|---|
| `notebooks/artyom/` | the notebooks, with all results stored inside |
| [`src/artyom/`](../../src/artyom/README.md) | the code, the plans and the test protocols |
| `figures/artyom/` | the pictures of this page, numbered by step |
| `data/artyom/` | two small result tables |

**To read,** nothing has to be installed: open the notebooks on GitHub.

**To try the final method,** run [`example_one_lizard.py`](../../src/artyom/example_one_lizard.py): one lizard, no graphics card, a few seconds.

**To run the notebooks,** `00a` needs only NumPy and Matplotlib; `00b` and `00c` also need a graphics card and CuPy. Notebooks `01` to `09` read stored simulations (4.7 GB), which are not in the repository. [`src/artyom/README.md`](../../src/artyom/README.md) explains how to make them again.
