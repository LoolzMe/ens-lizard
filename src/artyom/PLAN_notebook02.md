# Plan for notebook `02_reduced_models.ipynb` — per-scale RD models vs the 3D reference

Instructions for the coding agent. Read this whole file before writing code. Work in the `Lizard/` folder.

## 0. Context (what already exists)

- `rd3d_reference.py` — module from notebook 01. Use its functions, do not duplicate them:
  `read_vtk_structured_grid`, `lattice_centres`, `scales_inside_domain`, `scale_core_labels`, `scale_states`,
  `is_green`, `scale_by_scale_error`, `cell_states`, plotting: `apply_paper_style`, `plot_pattern`,
  `plot_profiles`, `plot_error_histogram`, `panel_letter`, `label_box`. Constants: `SCALE_SPACING`.
  Grid arrays are `[k, j, i]` = `[z-layer, y-row, x-column]`; points shape `(nz, ny, nx, 3)`.
- `runs/` — 3D reference runs of the authors' GPU solver RD-Curvilinear (Current Biology 2022):
  - `runs/A_authors_example/` homogeneous skin (64 scales, 258x228x6 nodes); outputs `output*.vtk`
    (list with `rd.list_outputs`), input `grid_input.vtk`, `controlFile.txt`.
  - `runs/C_heterogeneous_seed_XXX/` same, on skins with random centre/edge heights.
  - `runs/heterogeneous_results.npz` — per-scale final states of the 3D runs, errors, scale centres.
  If `runs/` is missing or empty, build and test everything on synthetic data first (Section 7) and stop
  before Section 5; tell the user.
- Figures: style of Fofonjka & Milinkovitch 2021 (call `rd.apply_paper_style()`; each scale drawn as one
  uniform green or black cell via `rd.plot_pattern`; panel letters; no relief shading).
- Code style required by the user: simplest readable code, full descriptive variable names
  (`sigma_edge`, not `se`), short comments, no unnecessary loops (vectorise with numpy/scipy.sparse).
  Put reusable functions in a new module `drd_models.py`; keep the notebook for steps, checks and figures.
  Every notebook section starts with a markdown cell explaining what is done and why, defining terms.

## 1. Goal

Compare two per-scale ("discrete RD", dRD) models against the 3D reference on the same skins:

- **Model U** (published): one uniform coupling for all borders,
  `dU_i/dt = R(U_i) + alpha * D * sum_{j in N(i)} (U_j - U_i)`.
  It ignores geometry, so it predicts the same pattern on every skin.
- **Model G** (ours): couplings from the skin geometry (resistor-network / pore-network upscaling),
  `dU_i/dt = R(U_i) + kappa * (D / V_i) * sum_j G_ij (U_j - U_i)`,
  `V_i` = volume of scale i, `G_ij` = diffusive conductance between scales i and j (Section 3).

`U_i = (u_i, v_i, w_i)`; `D = diag(Du, Dv, Dw)`; `R` = piecewise-linear reactions (Section 2).
Each model has exactly one free scalar (`alpha` or `kappa`), fitted **only on Run A** (homogeneous).
Heterogeneous runs are a held-out test set: never used for fitting.

Question answered: does Model G predict which scales change colour because of the geometry?

## 2. Shared ingredients (`drd_models.py`)

1. **Parameters** — parse `controlFile.txt` (keyword value per line; `#` comments) into a dict.
2. **Reactions** — for state arrays `u, v, w` of shape `(n_scales,)`:
   `F = clip(c1 v + c2 w + c3, 0, maxF)`, `G = clip(c4 u + c5 w + c6, 0, maxG)`,
   `H = clip(c7 u + c8 v + c9, 0, maxH)`; rates `F - cu u`, `G - cv v`, `H - cw w`.
3. **Initial condition** — per-scale mean of the 3D initial fields in `grid_input.vtk`, computed with
   `rd.scale_states` (same central-region average used for the 3D outputs). Scales = `rd.scales_inside_domain`.
   Decide and document how border scales cut by the domain edge are handled (keep them, with their real
   volume and conductances; the no-flux border then needs no special treatment).
4. **Neighbours** — pairs of lattice centres closer than 1.1 * `SCALE_SPACING` (Model U).
5. **Growth** — the 3D solver includes logistic growth (control keys `gParam0..2`, `gdt`, `initTime`,
   `finalTime`, `timeStep`). Implement Current Biology 2022 Eqs. 19–21: coupling multiplied by
   `(S_ref / S(t))^2`, RD time = `gdt` x growth time, with
   `S(t) = gParam0 / (exp(-gParam1 * (t - gParam2)) + 1)` (this form gives S from ~0.5 to ~1.05 over
   `initTime..finalTime`; verify and state the assumption). Integrate over the same time span as the 3D
   run. Any residual mismatch in time scale is absorbed by the single fitted scalar, equally for both models.
6. **Integrator** — function `integrate(initial_states, coupling_matrix, volumes, params, dt, scheme)`
   with schemes: `"euler"` (forward Euler), `"rk4"`, `"imex"` (diffusion implicit with a prefactorised
   sparse matrix, reactions explicit). Coupling as a sparse matrix; no Python loops over scales.
   Return the final state and optionally snapshots at the 3D output times.

## 3. Conductances G_ij (Model G)

On each skin's own `grid_input.vtk`:

1. Thickness map `h(x, y) = top - bottom` = `points[-1,...,2] - points[0,...,2]` on the `(ny, nx)` grid.
2. Thickness-weighted 2D diffusion operator (Fick–Jacobs): graph Laplacian on the pixel grid with face
   weights `h_face * (face length / node distance)`. Face average of `h`: implement both arithmetic and
   harmonic means (tested in Section 6).
3. Cores = columns inside the central region of each scale (`rd.scale_core_labels`, default 30% of the
   scale area). Free nodes = all other columns.
4. For each scale i: concentration 1 on core i, 0 on all other cores, solve the steady problem on the free
   nodes, compute the net flux into each core j → `G_ij`. Factorise the free-node matrix once
   (`scipy.sparse.linalg.splu`) and back-substitute for every scale (only the right-hand side changes).
   Symmetrise `G = (G + G.T)/2` only after checking the asymmetry is at round-off level.
5. `V_i` = sum of `h` x pixel area over the Voronoi cell of scale i.
6. Keep couplings beyond nearest neighbours (expected < 1% of the total); report their share.

## 4. Fitting the single scalar (Run A only)

For each model, scan `alpha` (resp. `kappa`) on a log grid, then refine (golden-section or `minimize_scalar`)
to minimise E_sbs (`rd.scale_by_scale_error`) between the model's final per-scale state and Run A's.
Report also the number of colour flips vs Run A. Plot error vs scalar. Freeze the fitted values.

## 5. Evaluation on held-out heterogeneous skins

For every seed s: run Model U (identical for all s) and Model G (with that skin's G, V) from the same
initial condition. Compute, against the matching 3D run C_s:

| Quantity | Definition |
|---|---|
| E_sbs, colour mismatch | `rd.scale_by_scale_error(model_s, 3D_s)` |
| geometry-flip set (3D) | scales whose colour differs between 3D_s and Run A |
| geometry-flip set (model) | scales whose colour differs between model_s and model on Run A geometry |
| flip recall / precision | overlap of the two sets (Model U has recall 0 by construction) |
| chance level | expected overlap for the same number of randomly chosen flips |

Statistics: paired Wilcoxon signed-rank test of E_sbs(Model G) vs E_sbs(Model U) over seeds.
Success: Model G's error on heterogeneous skins stays near its Run A error and is significantly below
Model U's; flip recall/precision clearly above chance.

Figures (paper-2 style): (A) 3D run, Model U, Model G top views for 2 seeds with wrong scales circled;
(B) histograms of E_sbs for both models; (C) recall/precision per seed vs chance.

## 6. Numerical-methods tests (required; each prints PASS/FAIL with the measured numbers)

**Conductance solver**
1. *Analytic check, uniform strip*: rectangle of constant thickness h0, two "cores" = the two end
   columns → G = h0 * width / length. Relative error < 1e-10.
2. *Analytic check, 1D varying thickness*: thickness h(x) between two cores → G = 1 / ∫ dx / h(x)
   (harmonic mean, Fick–Jacobs). Show error decreasing with grid refinement; report observed order.
3. *Grid convergence on the real skin*: interpolate `h` to 2x and 4x finer grids (cores rescaled), recompute
   G_ij; report relative change of G per refinement and the observed convergence order (Richardson).
   Pass if the 1x → 2x change is below 2%; otherwise use the finer grid.
4. *Structure*: G symmetric to round-off; all off-diagonal G_ij ≥ 0; resulting graph Laplacian has zero
   row sums (mass conservation) and non-positive eigenvalues.
5. *Choices*: arithmetic vs harmonic face mean; core fraction 20%, 30%, 40%. Report the spread of G_ij and
   the effect on the final pattern (E_sbs between variants). Results must not hinge on these choices.

**Time integration**
6. *Stability bound*: compute the largest eigenvalue magnitude of the linear part
   (reaction Jacobian in the central region ⊕ coupling Laplacian, scaled by the growth factor at its
   maximum). Predict the forward-Euler limit `dt_max = 2 / |lambda_max|`. Run at 0.9·dt_max (stable) and
   1.1·dt_max (must blow up or oscillate). Report both models' dt_max and the dt used.
7. *Convergence order*: same initial condition, dt = dt0, dt0/2, dt0/4, dt0/8 vs a reference (RK4 at
   dt0/64). Report the error in the final continuous state and the observed order for Euler, RK4, IMEX.
   Note: the clipped (piecewise-linear) reactions are not smooth, so the order may drop; measure it,
   don't assume it.
8. *Colour convergence*: the final green/black pattern must be identical for all dt below the chosen one
   (zero colour mismatch vs the reference). (A pilot showed Euler with dt = 1 is converged for the
   published dRD; re-check with growth and Model G.)
9. *Conservation*: reactions switched off → total mass sum_i V_i U_i constant to < 1e-12 relative (Model G),
   and the state relaxes to the volume-weighted mean.
10. *Positivity*: with reactions on, concentrations stay ≥ 0 at the chosen dt.

**Linear stability analysis (Turing on the graph)**
11. Eigen-decompose each coupling operator (Model U: graph Laplacian; Model G: V^-1-weighted
    Laplacian, symmetrised with V^1/2). For each eigenvalue λ_m, growth rate = max real eigenvalue of
    `J - λ_m D` (J = reaction Jacobian at the homogeneous steady state). Plot growth rate vs λ_m for both
    models and for Run A geometry. Check the uniform state is stable without coupling and unstable with it
    (Turing condition), and compare the most unstable eigenvectors with the final patterns.

**Sensitivity floor**
12. *Initial-condition noise*: perturb the initial per-scale states by relative 1e-6 and 1e-3 (10 samples
    each) and report the colour mismatch caused. Model-vs-3D differences are only meaningful if they exceed
    this floor. Also report Run B vs Run A (from notebook 01) as the floor of the 3D reference itself.

## 7. Synthetic end-to-end test (before touching real runs)

Build a fake "3D run" by taking Model G's own output on a heterogeneous skin as the reference. Model G must
then reach E_sbs ≈ 0 with the true kappa; Model U must not. This validates the evaluation code.

## 8. Deliverables

- `drd_models.py` (functions above, docstrings).
- `02_reduced_models.ipynb`, sections in this order: setup → conductances + tests 1–5 → integrator +
  tests 6–10 → linear stability (11) → sensitivity floor (12) → synthetic test (7) → fitting on Run A →
  evaluation on heterogeneous skins → figures → summary table of all PASS/FAIL and key numbers.
- `runs/reduced_models_results.npz` with fitted scalars, per-seed errors, flip sets, G matrices.
- Do not modify `rd3d_reference.py` except to add clearly needed helpers; do not modify `runs/`.

## 9. Not in scope (later notebooks)

2D continuum (Fick–Jacobs/Bradley) reference, sub-clustering (PRX 2023), real-lizard data.
