Independent check of the 3D simulation (check C2 in PROTOCOL_08.md). A second 3D solver, written from the equations only, without looking at `implicit_rd.py`:
finite volumes instead of finite elements (`space.py`), a 4th-order Runge-Kutta method instead of BDF2 (`tableau.py`, `rd.c`, called by `mine.py` and `mine3.py`).

    gcc -O3 -march=native -fopenmp -shared -fPIC rd.c -o rd.so -lm
    python3 run_mine.py A fv 6 5 0 1e-4        (piece of skin, method, pixel size, vertical cells, kind of start 0-2, tolerance)
    python3 theirs.py ...                      (the same piece with implicit_rd.py, GPU)

Result: `../check_independent.npz`, largest difference of a scale average in % of the green-black distance, for pixels of 6, 4 and 3 units.
