import numpy as np


def save_rd_state(
    path: str,
    u: np.ndarray,
    v: np.ndarray,
    w: np.ndarray,
    z_max: np.ndarray,
    is_border: np.ndarray,
    nearest_id: np.ndarray,
    eps: float,
    hp_ratio: float,
    solver_name: str,
):
    """
    Standard 3D Reaction-Diffusion steady-state output contract.
    Both Vlad's CuPy solver and Artem's 3D solver export this schema so all
    downstream observables (Eq. 18 E_bar, C(r), CA extraction, topology)
    operate identically on either simulation backend.
    """
    u_arr = np.asarray(u, dtype=np.float32)
    v_arr = np.asarray(v, dtype=np.float32)
    w_arr = np.asarray(w, dtype=np.float32)
    z_arr = np.asarray(z_max, dtype=np.int32)
    b_arr = np.asarray(is_border, dtype=bool)
    n_arr = np.asarray(nearest_id, dtype=np.int32)

    if u_arr.ndim != 3 or u_arr.shape != v_arr.shape or u_arr.shape != w_arr.shape:
        raise ValueError(f"u, v, w must have matching 3D shapes (nz, ny, nx), got {u_arr.shape}")
    _, ny, nx = u_arr.shape
    if z_arr.shape != (ny, nx) or b_arr.shape != (ny, nx) or n_arr.shape != (ny, nx):
        raise ValueError(f"2D geometry arrays must match (ny, nx) = {(ny, nx)}, got {z_arr.shape}")

    np.savez_compressed(
        path,
        u=u_arr,
        v=v_arr,
        w=w_arr,
        z_max=z_arr,
        is_border=b_arr,
        nearest_id=n_arr,
        eps=np.float32(eps),
        hp_ratio=np.float32(hp_ratio),
        solver_name=str(solver_name),
    )


def load_rd_state(path: str) -> dict:
    d = np.load(path, allow_pickle=False)
    return {k: d[k] for k in d.files}
