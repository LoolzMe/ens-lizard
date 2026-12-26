"""GPU runs for notebook 02b (run once from the Lizard folder after `source third_party/env.sh`):
  1. pure-diffusion probes of RD-Curvilinear on Run A and on the heterogeneous skins with the most 3D flips;
  2. Run A again with dense snapshots (every 20 iterations), reduced to per-scale states (margin analysis).
Outputs are reduced to small .npz files and the large VTK files are deleted. Finished runs are skipped."""
import os
import shutil
import sys
import time

import numpy as np

import diffusion_probe as probe
import drd_models as drd
import rd3d_reference as rd

RUNS = "runs"
BINARY, LIBRARY_PATH = os.environ["RD_CURVILINEAR_BINARY"], os.environ["RD_CURVILINEAR_LIBRARY_PATH"]
TEMPLATE = os.path.join(RUNS, "A_authors_example", "controlFile.txt")
PROBE_DIFFUSION, PROBE_ITERATIONS, PROBE_SAVE_EVERY = 0.25, 300, 10
PROBE_SKINS = {"A": os.path.join(RUNS, "A_authors_example")} | {
    f"seed_{seed:03d}": os.path.join(RUNS, f"C_heterogeneous_seed_{seed:03d}") for seed in (5, 8, 3)}

reference_points = rd.read_vtk_structured_grid(os.path.join(RUNS, "A_authors_example", "grid_input.vtk"))["points"]
centres = rd.scales_inside_domain(reference_points)
x, y = drd.grid_axes(reference_points)
inner = (centres[:, 0] > x.min() + 100) & (centres[:, 0] < x.max() - 100) & \
        (centres[:, 1] > y.min() + 100) & (centres[:, 1] < y.max() - 100)
sources, _ = probe.choose_sources(centres, inner)

for name, skin_directory in PROBE_SKINS.items():
    start = time.time()
    points = rd.read_vtk_structured_grid(os.path.join(skin_directory, "grid_input.vtk"))["points"]
    probe.run_probe(BINARY, LIBRARY_PATH, os.path.join(RUNS, f"P_diffusion_probe_{name}"), points, centres, sources,
                    TEMPLATE, PROBE_DIFFUSION, PROBE_ITERATIONS, PROBE_SAVE_EVERY)
    print(f"probe {name}: {time.time() - start:.0f} s", flush=True)

dense_directory = os.path.join(RUNS, "A_dense_snapshots")
dense_file = os.path.join(dense_directory, "scale_states.npz")
if not os.path.exists(dense_file):
    start = time.time()
    os.makedirs(dense_directory, exist_ok=True)
    shutil.copy(os.path.join(RUNS, "A_authors_example", "grid_input.vtk"), dense_directory)
    rd.write_control_file(TEMPLATE, os.path.join(dense_directory, "controlFile.txt"), "grid_input.vtk", "output",
                          {"saveIter": 20})
    rd.run_solver(BINARY, dense_directory, "controlFile.txt", library_path=LIBRARY_PATH)
    core_labels = rd.scale_core_labels(reference_points, centres)
    outputs = rd.list_outputs(dense_directory)
    states = [rd.scale_states(r["points"], r["fields"], core_labels, len(centres))
              for r in map(rd.read_vtk_structured_grid, outputs)]
    steps = probe.completed_steps(os.path.join(dense_directory, "solver.log"), 20, len(outputs))
    np.savez(dense_file, steps=steps, states=np.array(states))
    for path in outputs + [os.path.join(dense_directory, "grid_input.vtk")]:
        os.remove(path)
    print(f"dense Run A: {time.time() - start:.0f} s", flush=True)
print("done", file=sys.stderr)
