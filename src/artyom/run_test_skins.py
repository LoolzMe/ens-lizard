"""Held-out 3D runs of the authors' solver (seeds 10-29) for the final model comparison (notebook 03).
Same recipe as Runs C of notebook 01, stored as runs/T_test_seed_XXX. Finished runs are skipped.
Usage: source third_party/env.sh; python run_test_skins.py"""
import os
import time
from pathlib import Path

import rd3d_reference as rd

RUNS = Path("runs")
EXAMPLE = RUNS / "A_authors_example"
TEST_SEEDS = range(10, 30)

if __name__ == "__main__":
    reference = rd.read_vtk_structured_grid(EXAMPLE / "grid_input.vtk")
    for seed in TEST_SEEDS:
        directory = RUNS / f"T_test_seed_{seed:03d}"
        if (directory / "finished.txt").exists():
            continue
        directory.mkdir(exist_ok=True)
        points, _, _ = rd.heterogeneous_points(reference["points"], rd.ESTIMATED_SIGMA_CENTRE, rd.ESTIMATED_SIGMA_EDGE, seed)
        rd.write_input_grid(directory / "grid_input.vtk", points, reference["fields"])
        rd.write_control_file(EXAMPLE / "controlFile.txt", directory / "controlFile.txt", "grid_input.vtk", "output")
        start = time.time()
        rd.run_solver(os.environ["RD_CURVILINEAR_BINARY"], directory, library_path=os.environ["RD_CURVILINEAR_LIBRARY_PATH"])
        (directory / "finished.txt").write_text(f"{time.time() - start:.1f} s\n")
        print(seed, f"{time.time() - start:.0f} s", flush=True)
