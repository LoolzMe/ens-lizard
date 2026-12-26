# Lizard project — plan

**Question.** Can the discrete RD model (one node per scale) reproduce the authors' 3D simulations better if its
inter-scale couplings are computed from the skin geometry (steady-diffusion conductances) instead of one uniform,
partly arbitrary coupling? The reference throughout is the authors' own 3D solver.

## Phase 1 — 3D reference (notebook `01_reference_3D_curvilinear.ipynb`)

| Step | Content | Pass criterion |
|---|---|---|
| 1 | GPU + solver libraries (`setup_rd_curvilinear.sh`) | `nvidia-smi` works, no missing libraries |
| 2 | Authors' reference domain: 64 scales, 258×228×6 nodes | geometry matches Current Biology Fig. 5B |
| 3 | Our tools vs the authors' files (metric, VTK writer) | metric difference ≤ 1e-5, files identical |
| 4 | Heterogeneous domains (random centre/edge heights) | thickness histogram like Fig. 5C |
| 5 | **Run A**: authors' example, unchanged | runs; scale-by-scale green/black pattern |
| 6 | **Run B**: same domain written by our code | identical to Run A (E_sbs ≈ 0) |
| 7 | **Runs C**: heterogeneous domains (start with 10) | mean E_sbs ≈ 8.5% (Fig. 5D) |
| 8 | Benchmark figures (paper-2 style) | — |

## Phase 2 — reduced models on the same geometries (notebook 02)
1. Uniform-coupling dRD (published model); its single coupling fitted once on Run A.
2. Geometry-derived dRD: conductances G_ij from steady diffusion on each domain's thickness map; one global
   factor fitted on Run A only.
3. Optional: 2D Fick–Jacobs/Bradley continuum model.

## Phase 3 — comparison (notebook 03)
E_sbs and colour mismatch vs the matching 3D run; neighbourhood statistics; flip times; profiles and top views
with the same plotting functions. Success = geometry-derived dRD stays near its homogeneous-domain error on
heterogeneous domains, while the uniform dRD's error grows.

## Assumptions made so far (to confirm with the authors)
- σ_c, σ_e are not published; estimated from digitised Fig. 5C as 15 and 12 grid units (good fits: 14–17, 11–13).
- Per-edge heights are blended over 4 grid cells near scale corners; edges thinner than 4 units are redrawn.
- Scale colour = mean (u, v, w) over the central 30% of each scale (PRX 2023), green when v > u.
- `dScale` in the control file is undocumented; all control parameters are kept as in the authors' example.

## Folder layout
```
Lizard/
  PLAN.md
  setup_rd_curvilinear.sh        one-time setup (WSL)
  rd3d_reference.py              I/O, metric, geometry, runner, analysis, figures
  01_reference_3D_curvilinear.ipynb
  third_party/                   created by the setup script (solver + libraries)
  runs/                          created by the notebook (A_, B_, C_ runs, results .npz)
```
