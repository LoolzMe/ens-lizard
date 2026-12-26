# Artem's code

The guide through the project, step by step with pictures, is in [`notebooks/artyom/README.md`](../../notebooks/artyom/README.md).

## Try the final method (processor only, seconds)

From this folder, get the parameters of the 2022 paper once, from the authors' public repository:

```bash
git clone --depth 1 https://github.com/LANEvol/RD-Curvilinear.git third_party/RD-Curvilinear
mkdir -p runs/A_authors_example && cp third_party/RD-Curvilinear/example/controlFile.txt runs/A_authors_example/
```

Then simulate one computer-made lizard (NumPy, SciPy and Matplotlib are enough):

```bash
python example_one_lizard.py
```

![Example: skin, start, adult pattern](../../figures/artyom/09_example_one_lizard.png)

## Main files

| Step | File | Content |
|---|---|---|
| 3 | `paper_2021.py` | 3D on a regular grid (`Voxels`), smooth 3D (`Smooth3D`), and the 2D methods of the 2021 paper |
| 3 | `explicit_rd.py` | explicit time stepping (RKL2), graphics card |
| 4 | `rd3d_reference.py`, `setup_rd_curvilinear.sh` | reads, writes and runs the authors' 3D program |
| 4 | `fem3d.py`, `implicit_rd.py` | **our 3D simulation, the judge of all tests** |
| 4 | `independent_solver/` | a third 3D program, written separately as a check |
| 5 | `drd_models.py`, `scale_closure.py`, `paper_2022.py` | models with one value per scale |
| 6 | `thin_layer_theory.py` | 3D → 2D with the full slope correction |
| 6 | `subscale_network.py` | 2D → about 60 values per scale |
| 6 | **`skin_to_model.py`** | **the final tool: from two surfaces to the adult pattern** |
| 7 | `random_lizards.py`, `random_bumps.py` | the large test |
| 7 | `evidence.py`, `audit_results.py` | statistics, and a second evaluation with separate code |
| 8 | `time_integrators.py`, `study_integrators.py` | ten time methods, stability, adaptive steps |

The other files are single experiments; the first lines of each say which notebook uses it. `PROTOCOL_*.md` are the rules written down before each test, `PLAN*.md` the early plans.

## Repeat the notebooks

- Notebooks `01` to `09` start with a small extra cell that switches to this folder. They read stored results from `runs/`, which is not in git (4.7 GB). Ask Artem for the folder, or make the results again.
- The last section of notebooks `08` and `09` lists the commands. The large test takes about 1.5 hours on an RTX 4080 Laptop and 16 processor cores.
- Notebook `01` needs the authors' program: run `bash setup_rd_curvilinear.sh` once (about 0.6 GB). The real animal in notebook `05` needs `git clone https://github.com/LANEvol/Discrete-RD.git third_party/Discrete-RD`.
- 3D simulations need an NVIDIA graphics card and CuPy.

## Known gaps

- **CuPy:** the repository rule in `CLAUDE.md` allows `import cupy` only in `src/vlad/cuda_rd.py`. This separate solver needs CuPy as well, so the rule should be extended to `src/artyom/`.
- **Shared format:** no result has been exported with `src/shared/io_contract.py` yet, so `compare_solvers.ipynb` cannot compare the two solvers.
- **Colour conversion:** `runs/real_lizard/colour_conversion.npz` (1 kB, included) turns photo colours into start values. The script that made it was not kept.
