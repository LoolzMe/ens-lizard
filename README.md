# ENS Lizard Simulation Repository

This repository combines a 3D reaction-diffusion implementation, a discrete reaction-diffusion and cellular-automaton analysis, and shared snapshot contracts for solver comparison.

## Repository layout and isolation

- `src/vlad/`: Vlad implementation code.
- `notebooks/vlad/`: Vlad notebooks.
- `src/artyom/`: Artem implementation code.
- `notebooks/artyom/`: Artem notebooks.
- `src/shared/`: shared constants and the common `.npz` solver contract.
- `data/snapshots/`: generated local solver snapshots. Snapshot files are ignored by Git.
- `figures/`: generated figures.

Vlad works only under `src/vlad/` and `notebooks/vlad/` on branch `vlad`. Artem works only under `src/artyom/` and `notebooks/artyom/` on branch `artyom`. Shared scientific constants belong in `src/shared/parameters.py`, and solver output belongs in `src/shared/io_contract.py`.

## Artem Git workflow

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

## Artem 3D solver integration

Keep the independent 3D solver intact. Drop its existing code and notebooks into `src/artyom/` and `notebooks/artyom/`. Export the steady-state result with the shared contract:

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

Run `notebooks/shared/compare_solvers.ipynb` to compare the pattern against Vlad's snapshot and cross-verify Eq. 18 homogeneity error `E_bar`.

## Hardware requirements

CuPy and CUDA imports are isolated inside `src/vlad/cuda_rd.py` and `notebooks/vlad/01_3d_finite_difference.ipynb`. The remaining modules and `notebooks/vlad/02_ca_and_topology.ipynb` run on CPU with NumPy and SciPy.
