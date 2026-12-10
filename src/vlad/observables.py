import numpy as np
import matplotlib.pyplot as plt
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components


def compute_homogeneity_error_np(u, v, nearest_id, is_border, unique_prisms=None):
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    nearest = np.asarray(nearest_id)
    border = np.asarray(is_border, dtype=bool)
    g = np.clip((v_arr - u_arr) / (v_arr + u_arr + 1e-12) + 0.5, 0.0, 1.0)
    if unique_prisms is None:
        unique_prisms = np.unique(nearest[~border])
    e_3d, e_top, e_bot = [], [], []
    for p in unique_prisms:
        mask = (nearest == p) & (~border)
        if np.sum(mask) < 20:
            continue
        gp_3d = np.mean(g[:, mask])
        gp_top = np.mean(g[-1, mask])
        gp_bot = np.mean(g[0, mask])
        e_3d.append(min(1.0 - gp_3d, gp_3d))
        e_top.append(min(1.0 - gp_top, gp_top))
        e_bot.append(min(1.0 - gp_bot, gp_bot))
    if not e_3d:
        return 0.0, 0.0, 0.0, g
    return float(np.mean(e_3d)), float(np.mean(e_top)), float(np.mean(e_bot)), g


def analyze_rd_stability_and_dispersion(eps=0.9, dt=0.01):
    c1, c2, c4, c5, c7, c8 = -0.04, -0.056, -0.05, 0.0, 0.016, -0.03
    cu, cv, cw = 0.02, 0.025, 0.06
    Du, Dv, Dw = 1.125, 1.125, 13.5
    mu_w = Dw * dt / (eps**2)
    G_nyquist = 1.0 - dt * (cw + 12.0 * Dw / (eps**2))
    print("=== 1. Von Neumann High-Frequency Stability ===")
    print(f"Diffusion number mu_w = Dw*dt/eps^2 = {mu_w:.5f} (Stability limit: 1/6 = {1/6:.5f})")
    print(f"Nyquist amplification factor G_min  = {G_nyquist:.5f} (Stable if |G_min| <= 1.0)")
    k_vals = np.linspace(0, np.pi / eps, 1000)
    lam_vals = -(4.0 / eps**2) * np.sin(k_vals * eps / 2.0) ** 2
    G_max_k = []
    growth_rate_sigma = []
    J_react = np.array([[-cu, c1, c2], [c4, -cv, c5], [c7, c8, -cw]])
    D_diag = np.array([Du, Dv, Dw])
    for lam in lam_vals:
        J_k = J_react + np.diag(D_diag * lam)
        eig_G = np.linalg.eigvals(np.eye(3) + dt * J_k)
        eig_J = np.linalg.eigvals(J_k)
        G_max_k.append(np.max(np.abs(eig_G)))
        growth_rate_sigma.append(np.max(np.real(eig_J)))
    G_max_k = np.array(G_max_k)
    growth_rate_sigma = np.array(growth_rate_sigma)
    turing_mask = k_vals < 0.5
    idx_peak = np.argmax(growth_rate_sigma[turing_mask])
    k_peak = k_vals[turing_mask][idx_peak]
    wavelength = 2 * np.pi / k_peak
    G_peak = G_max_k[turing_mask][idx_peak]
    print(f"\n=== 2. Turing Dispersion & Pattern Wavelength ===")
    print(f"Fastest-growing wavenumber k_max    = {k_peak:.4f} rad/unit")
    print(f"Predicted stripe wavelength Lambda  = {wavelength:.1f} spatial units")
    print(f"Peak amplification factor G(k_max)  = {G_peak:.6f} per step")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(k_vals[turing_mask], G_max_k[turing_mask], "b-", lw=2)
    ax1.axhline(1.0, color="r", linestyle="--", label="G = 1 (Neutral)")
    ax1.axvline(k_peak, color="g", linestyle=":", label=f"Peak Lambda = {wavelength:.1f}")
    ax1.set_title("Turing Instability Band")
    ax1.set_xlabel("Wavenumber k")
    ax1.set_ylabel("Amplification Factor G(k)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)
    ax2.plot(k_vals, G_max_k, "k-", lw=1.5)
    ax2.axhline(1.0, color="r", linestyle="--", label="Stability Threshold |G| = 1")
    ax2.set_title("Full Von Neumann Spectrum")
    ax2.set_xlabel("Wavenumber k")
    ax2.set_ylabel("Spectral Radius rho(G(k))")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()
    return k_vals, G_max_k, k_peak, wavelength


def get_c_r(is_green_vec, dist_scales):
    s = np.where(np.asarray(is_green_vec, dtype=bool), 1.0, -1.0)
    s0 = s - np.mean(s)
    prod = np.outer(s0, s0)
    r_bins = np.linspace(0.5, 5.5, 11)
    r_cent = 0.5 * (r_bins[:-1] + r_bins[1:])
    cr = [1.0]
    for b in range(len(r_bins) - 1):
        m = (dist_scales >= r_bins[b]) & (dist_scales < r_bins[b + 1])
        cr.append(np.mean(prod[m]) / (np.var(s) + 1e-8) if np.any(m) else 0.0)
    return np.concatenate([[0.0], r_cent]), np.array(cr)


def get_fig6b_histograms(is_green_vec, adj_hex):
    nG = (np.asarray(is_green_vec, dtype=np.float32) @ adj_hex.T).astype(int)
    nB = 6 - nG
    g_around_b = np.bincount(nG[~is_green_vec], minlength=7) / max(np.sum(~is_green_vec), 1)
    b_around_g = np.bincount(nB[is_green_vec], minlength=7) / max(np.sum(is_green_vec), 1)
    return g_around_b, b_around_g


def analyze_green_polymers(
    is_green_vec, adj_mat, coords, d_scale, n_cols=24, n_rows=24
):
    is_green_vec = np.asarray(is_green_vec, dtype=bool)
    green_idx = np.where(is_green_vec)[0]
    adj_green = adj_mat[np.ix_(green_idx, green_idx)]
    n_clusters, labels = connected_components(csr_matrix(adj_green), directed=False)
    cluster_sizes = []
    radii_of_gyration = []
    cluster_id_map = np.full(len(is_green_vec), -1, dtype=int)
    for c_id in range(n_clusters):
        nodes_in_c = green_idx[labels == c_id]
        size_N = len(nodes_in_c)
        cluster_sizes.append(size_N)
        cluster_id_map[nodes_in_c] = c_id
        if size_N >= 2:
            pts = coords[nodes_in_c] / d_scale
            dx = pts[:, 0] - pts[0, 0]
            dy = pts[:, 1] - pts[0, 1]
            Lx_s = n_cols
            Ly_s = n_rows * np.sqrt(3) / 2.0
            dx -= np.round(dx / Lx_s) * Lx_s
            dy -= np.round(dy / Ly_s) * Ly_s
            pts_unwrapped = np.column_stack([dx, dy])
            center = np.mean(pts_unwrapped, axis=0)
            rg = np.sqrt(np.mean(np.sum((pts_unwrapped - center) ** 2, axis=1)))
            radii_of_gyration.append((size_N, rg))
    return np.array(cluster_sizes), np.array(radii_of_gyration), cluster_id_map


def compute_hex_topology(is_green_vec, adj_mat):
    is_green = np.asarray(is_green_vec, dtype=bool)
    g_idx = np.where(is_green)[0]
    b_idx = np.where(~is_green)[0]
    V_G = int(len(g_idx))
    if V_G == 0:
        return {
            "beta_0 (Green Chains)": 0,
            "beta_1 (Black Holes)": 0,
            "Euler chi (beta_0 - beta_1)": 0,
            "Green Edges E_G": 0,
            "Green Triangles F_G (Blobbiness)": 0,
            "1-Wide Chain Fraction (deg<=2)": 0.0,
        }
    adj_G = adj_mat[np.ix_(g_idx, g_idx)].astype(np.float64)
    E_G = int(np.sum(adj_G) // 2)
    F_G = int(np.round(np.trace(adj_G @ adj_G @ adj_G) / 6.0))
    beta_0, _ = connected_components(csr_matrix(adj_G), directed=False)
    beta_0 = int(beta_0)
    if len(b_idx) > 0:
        adj_B = adj_mat[np.ix_(b_idx, b_idx)]
        n_b_comp, _ = connected_components(csr_matrix(adj_B), directed=False)
        beta_1 = int(max(0, n_b_comp - 1))
    else:
        beta_1 = 0
    chi_euler = int(beta_0 - beta_1)
    deg_G = np.sum(adj_G, axis=1)
    one_wide_frac = float(np.mean(deg_G <= 2) * 100.0)
    return {
        "beta_0 (Green Chains)": beta_0,
        "beta_1 (Black Holes)": beta_1,
        "Euler chi (beta_0 - beta_1)": chi_euler,
        "Green Edges E_G": E_G,
        "Green Triangles F_G (Blobbiness)": F_G,
        "1-Wide Chain Fraction (deg<=2)": one_wide_frac,
    }
