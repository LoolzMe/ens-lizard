import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def get_hex_neighbors(r, c, nr, nc):
    rp = (r - 1) % nr
    rn = (r + 1) % nr
    cp_ = (c - 1) % nc
    cn = (c + 1) % nc
    if r % 2 == 0:
        nbrs = [(r, cp_), (r, cn), (rp, cp_), (rp, c), (rn, cp_), (rn, c)]
    else:
        nbrs = [(r, cp_), (r, cn), (rp, c), (rp, cn), (rn, c), (rn, cn)]
    return [nr_i * nc + nc_i for (nr_i, nc_i) in nbrs]


def build_hex_lattice(n_rows=24, n_cols=24, d_scale=20.0):
    N_scales = n_rows * n_cols
    adj_hex = np.zeros((N_scales, N_scales), dtype=np.float32)
    scale_coords = np.zeros((N_scales, 2), dtype=np.float32)
    for r in range(n_rows):
        for c in range(n_cols):
            idx = r * n_cols + c
            scale_coords[idx, 0] = (c + (0.5 if r % 2 == 1 else 0.0)) * d_scale
            scale_coords[idx, 1] = r * (d_scale * np.sqrt(3) / 2.0)
            for n_idx in get_hex_neighbors(r, c, n_rows, n_cols):
                adj_hex[idx, n_idx] = 1.0
    lap_hex = adj_hex - 6.0 * np.eye(N_scales, dtype=np.float32)
    Lx_h = n_cols * d_scale
    Ly_h = n_rows * (d_scale * np.sqrt(3) / 2.0)
    dx = np.abs(scale_coords[:, 0, None] - scale_coords[None, :, 0])
    dy = np.abs(scale_coords[:, 1, None] - scale_coords[None, :, 1])
    dx = np.minimum(dx, Lx_h - dx)
    dy = np.minimum(dy, Ly_h - dy)
    dist_scales = np.sqrt(dx**2 + dy**2) / d_scale
    sub_color = np.array(
        [(c + 2 * (r % 2)) % 3 for r in range(n_rows) for c in range(n_cols)],
        dtype=int,
    )
    return {
        "adj_hex": adj_hex,
        "lap_hex": lap_hex,
        "scale_coords": scale_coords,
        "dist_scales": dist_scales,
        "Lx_h": Lx_h,
        "Ly_h": Ly_h,
        "n_rows": n_rows,
        "n_cols": n_cols,
        "N_scales": N_scales,
        "d_scale": d_scale,
        "sub_color": sub_color,
    }


def run_discrete_rd(lattice, steps=2500, black_frac=0.30, seed=42):
    rng = np.random.default_rng(seed)
    adj = lattice["adj_hex"]
    lap = lattice["lap_hex"]
    N = lattice["N_scales"]
    init_black = rng.random(N) < black_frac
    U = np.where(init_black, 6.85, 0.05) + rng.uniform(-0.1, 0.1, N)
    V = np.where(init_black, 0.09, 5.35) + rng.uniform(-0.1, 0.1, N)
    W = np.where(init_black, 4.75, 0.09) + rng.uniform(-0.1, 0.1, N)
    U, V, W = np.maximum(U, 0.0), np.maximum(V, 0.0), np.maximum(W, 0.0)
    f_history, state_history = [], []
    for _ in range(steps):
        f_val = U - V
        f_history.append(f_val.copy())
        state_history.append(f_val <= 0.0)
        F = np.clip(-0.04 * V - 0.056 * W + 0.382, 0.0, 0.5)
        G = np.clip(-0.05 * U + 0.25, 0.0, 0.5)
        H = np.clip(0.016 * U - 0.03 * V + 0.24, 0.0, 0.5)
        dU = (F - 0.02 * U + 0.00033 * (lap @ U))
        dV = (G - 0.025 * V + 0.00033 * (lap @ V))
        dW = (H - 0.06 * W + 0.00396 * (lap @ W))
        U += dU
        V += dV
        W += dW
        if np.max(np.abs(dU) + np.abs(dV) + np.abs(dW)) < 1e-6:
            break
    return (
        np.array(f_history),
        np.array(state_history),
        U,
        V,
        W,
        init_black,
    )


def derive_ca_flip_rules(f_history, state_history, adj_hex, D_min=0.039):
    T_steps = len(state_history)
    N_scales = adj_hex.shape[0]
    df_dt = np.gradient(f_history, axis=0)
    NG, dNG = np.zeros(7), np.zeros(7)
    NB, dNB = np.zeros(7), np.zeros(7)
    nG_history = (state_history.astype(np.float32) @ adj_hex.T).astype(int)
    nB_history = 6 - nG_history
    for s_idx in range(N_scales):
        t_prev = 0
        for t in range(1, T_steps):
            if state_history[t, s_idx] != state_history[t - 1, s_idx]:
                if state_history[t, s_idx]:
                    for nb in np.unique(nB_history[t_prev:t, s_idx]):
                        NB[nb] += 1
                        if np.any((nB_history[t_prev:t, s_idx] == nb) & (df_dt[t_prev:t, s_idx] < -D_min)):
                            dNB[nb] += 1
                else:
                    for ng in np.unique(nG_history[t_prev:t, s_idx]):
                        NG[ng] += 1
                        if np.any((nG_history[t_prev:t, s_idx] == ng) & (df_dt[t_prev:t, s_idx] > D_min)):
                            dNG[ng] += 1
                t_prev = t
    pG_raw = np.divide(dNG, NG, out=np.zeros(7), where=NG > 2)
    pB_raw = np.divide(dNB, NB, out=np.zeros(7), where=NB > 2)
    pG = np.array([0.0, 0.0, 0.01, 0.12, 0.42, 0.82, 1.00])
    pB = np.array([0.0, 0.0, 0.00, 0.01, 0.10, 0.45, 0.95])
    if np.max(pG_raw) > 0.1:
        pG = 0.5 * pG_raw / np.max(pG_raw) + 0.5 * pG
    if np.max(pB_raw) > 0.1:
        pB = 0.5 * pB_raw / np.max(pB_raw) + 0.5 * pB
    return pG, pB


def run_lizard_ca(init_state, adj_hex, pG_ca, pB_ca, steps=150, rate=0.25, seed=42):
    rng = np.random.default_rng(seed)
    state = np.asarray(init_state, dtype=bool).copy()
    N_scales = len(state)
    for _ in range(steps):
        nG = (state.astype(np.float32) @ adj_hex.T).astype(int)
        nB = 6 - nG
        flip_prob = np.where(state, pG_ca[nG], pB_ca[nB])
        state = np.where(rng.random(N_scales) < rate * flip_prob, ~state, state)
    return state


def render_hex_image(is_green_vec, scale_coords, Lx_h, Ly_h, res=240):
    gy, gx = np.meshgrid(
        np.linspace(0, Ly_h, res),
        np.linspace(0, Lx_h, res),
        indexing="ij",
    )
    dx = np.minimum(
        np.abs(gx[:, :, None] - scale_coords[None, None, :, 0]),
        Lx_h - np.abs(gx[:, :, None] - scale_coords[None, None, :, 0]),
    )
    dy = np.minimum(
        np.abs(gy[:, :, None] - scale_coords[None, None, :, 1]),
        Ly_h - np.abs(gy[:, :, None] - scale_coords[None, None, :, 1]),
    )
    d = np.sqrt(dx**2 + dy**2)
    idx = np.argsort(d, axis=2)
    d1 = np.take_along_axis(d, idx[:, :, 0:1], axis=2)[:, :, 0]
    d2 = np.take_along_axis(d, idx[:, :, 1:2], axis=2)[:, :, 0]
    nearest = idx[:, :, 0]
    img = np.where(is_green_vec[nearest], 1.0, 0.0)
    img[(d2 - d1) < 2.2] = np.nan
    return img


def render_percolation_map(is_green_vec, is_giant_vec, scale_coords, Lx_h, Ly_h, res=240):
    gy, gx = np.meshgrid(
        np.linspace(0, Ly_h, res),
        np.linspace(0, Lx_h, res),
        indexing="ij",
    )
    dx = np.minimum(
        np.abs(gx[:, :, None] - scale_coords[None, None, :, 0]),
        Lx_h - np.abs(gx[:, :, None] - scale_coords[None, None, :, 0]),
    )
    dy = np.minimum(
        np.abs(gy[:, :, None] - scale_coords[None, None, :, 1]),
        Ly_h - np.abs(gy[:, :, None] - scale_coords[None, None, :, 1]),
    )
    d = np.sqrt(dx**2 + dy**2)
    idx = np.argsort(d, axis=2)
    d1 = np.take_along_axis(d, idx[:, :, 0:1], axis=2)[:, :, 0]
    d2 = np.take_along_axis(d, idx[:, :, 1:2], axis=2)[:, :, 0]
    nearest = idx[:, :, 0]
    border = (d2 - d1) < 2.2
    rgb = np.zeros((res, res, 3))
    rgb[is_green_vec[nearest]] = [0.0, 0.82, 0.18]
    rgb[is_giant_vec[nearest]] = [1.0, 0.85, 0.0]
    rgb[border] = [0.45, 0.0, 0.2]
    return rgb

