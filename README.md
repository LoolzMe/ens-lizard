# ENS Lizard Simulation Repository

This repository implements a multiscale numerical study of ocellated lizard (*Timon lepidus*) skin patterning: a 3D GPU reaction-diffusion solver on trenched hexagonal scales, a spectral reduction to 2D discrete reaction-diffusion (dRD), a 1-ring probabilistic cellular automaton (CA) with polymer and percolation analysis, inverse-Ising / detailed-balance tests, and shared snapshot contracts for cross-solver comparison.

## Repository layout

- `src/vlad/`:
  - `cuda_rd.py`: 3D finite-difference CUDA/CuPy solver (all `cupy` imports are isolated here).
  - `ca_models.py`: hexagonal scale lattice, 2D dRD integrator, and 1-ring probabilistic CA (CPU).
  - `observables.py`: Turing dispersion, 3D Von Neumann stability, 3D Bloch trench reduction, dRD spectral analysis, homogeneity error `E_bar`, spin correlation `C(r)`, polymer scaling, and Betti topology (CPU).
- `notebooks/vlad/`:
  - `01_3d_finite_difference.ipynb`: 3D GPU solver (flat-slab control, dispersion/stability, independent `hp/h` sweep, spin snapping, and `.npz` snapshot export).
  - `01b_3d_to_drd_reduction.ipynb`: 3D Bloch spectral reduction to 2D hexagonal dRD, dRD dispersion/stability, and steady-state dRD statistics (CPU).
  - `02_ca_and_topology.ipynb`: 1-ring CA baseline, 40-seed green polymer fractal scaling (`D_f`), and 30-trial correlated CA vs. random site percolation (CPU).
  - `03_ising_fitting_and_nonequilibrium.ipynb`: 40-seed 10-shell Glauber Ising `C(r)` fit vs. topology (`chi`, `F_G`), Kolmogorov cycle affinity proof, and *PRL* 2022 non-Glauber comparison (CPU).
- `src/artyom/` & `notebooks/artyom/`: Artem's independent 3D solver implementation and notebooks.
- `src/shared/`: shared scientific constants (`parameters.py`) and the common `.npz` solver contract (`io_contract.py`).
- `notebooks/shared/compare_solvers.ipynb`: cross-verification notebook comparing solver snapshots.
- `data/snapshots/`: local `.npz` solver snapshots (ignored by Git).
- `figures/vlad/`: generated figures exported directly by the notebooks.
- `report/`: LaTeX report (`main.tex`, `references.bib`) compiling against `figures/vlad/`.

## Branch and isolation workflow

Vlad works under `src/vlad/` and `notebooks/vlad/` on branch `vlad`. Artem works under `src/artyom/` and `notebooks/artyom/` on branch `artyom`. Shared scientific constants belong in `src/shared/parameters.py`, and solver outputs use `src/shared/io_contract.py`.

### Artem Git workflow

```bash
git clone https://github.com/LoolzMe/ens-lizard.git
cd ens-lizard
git checkout artyom
git pull origin main
git add src/artyom/ notebooks/artyom/
git commit -m "Add independent 3D solver integration"
git push origin artyom
```

Open a Pull Request from `artyom` into `main` on GitHub after pushing.

### Artem 3D solver integration

Keep the independent 3D solver intact under `src/artyom/` and `notebooks/artyom/`, and export the steady-state result using the shared contract:

```python
from src.shared.io_contract import save_rd_state

save_rd_state(
    "data/snapshots/artyom_hp03.npz",
    u,
    v,
    w,
    z_max,
    is_border,
    nearest_id,
    eps,
    hp_ratio,
    solver_name="artyom",
)
```

Run `notebooks/shared/compare_solvers.ipynb` to compare the pattern against Vlad's snapshot (`vlad_hp03.npz` / `vlad_hp10.npz`) and cross-verify Eq. 18 homogeneity error `E_bar`.

## Hardware requirements

- **GPU (CUDA + CuPy):** Required only for `src/vlad/cuda_rd.py` (called by `notebooks/vlad/01_3d_finite_difference.ipynb`). All `cupy` imports are strictly isolated inside `src/vlad/cuda_rd.py`.
- **CPU (NumPy + SciPy):** `src/vlad/ca_models.py`, `src/vlad/observables.py`, and notebooks `01b`, `02`, and `03` run entirely on CPU.

## Building the report

```bash
cd report
pdflatex main.tex && bibtex main && pdflatex main.tex && pdflatex main.tex
```
