from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy import sparse
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components
from scipy.sparse.linalg import eigsh
from scipy.spatial.distance import pdist

from src.shared.parameters import DRD_PARAMS, RD_PARAMS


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


def get_interior_prisms(nearest_id, is_border, margin=10, min_pixels=20):
    """Return interior prism IDs and their pixel-coordinate centroids."""
    nearest = np.asarray(nearest_id)
    border = np.asarray(is_border, dtype=bool)
    if nearest.ndim != 2 or border.shape != nearest.shape:
        raise ValueError("nearest_id and is_border must be matching 2D arrays")
    if margin < 0:
        raise ValueError("margin must be non-negative")
    if min_pixels < 1:
        raise ValueError("min_pixels must be positive")

    ny, nx = nearest.shape
    interior = np.zeros((ny, nx), dtype=bool)
    if 2 * margin < ny and 2 * margin < nx:
        y_end = ny - margin if margin else ny
        x_end = nx - margin if margin else nx
        interior[margin:y_end, margin:x_end] = True

    valid_prisms = []
    centers = []
    yy, xx = np.indices((ny, nx))
    for prism_id in np.unique(nearest[interior & ~border]):
        mask = (nearest == prism_id) & ~border
        if np.count_nonzero(mask & interior) < min_pixels:
            continue
        valid_prisms.append(prism_id)
        centers.append((float(np.mean(xx[mask])), float(np.mean(yy[mask]))))

    return np.asarray(valid_prisms, dtype=nearest.dtype), np.asarray(
        centers, dtype=float
    ).reshape(-1, 2)


def compute_prism_spins_and_correlation(
    u,
    v,
    nearest_id,
    is_border,
    eps,
    prism_dist=18.0,
    margin=10,
    min_pixels=20,
):
    """Compute top-view prism spins and their normalized radial correlation."""
    u_arr = np.asarray(u)
    v_arr = np.asarray(v)
    nearest = np.asarray(nearest_id)
    border = np.asarray(is_border, dtype=bool)
    if u_arr.ndim != 3 or u_arr.shape != v_arr.shape:
        raise ValueError("u and v must have matching 3D shapes (nz, ny, nx)")
    if nearest.shape != u_arr.shape[1:] or border.shape != nearest.shape:
        raise ValueError("geometry arrays must match the spatial shape of u and v")
    if eps <= 0 or prism_dist <= 0:
        raise ValueError("eps and prism_dist must be positive")

    valid_prisms, centers = get_interior_prisms(
        nearest, border, margin=margin, min_pixels=min_pixels
    )
    g = np.clip((v_arr - u_arr) / (v_arr + u_arr + 1e-12) + 0.5, 0.0, 1.0)
    spins = np.empty(len(valid_prisms), dtype=float)
    for index, prism_id in enumerate(valid_prisms):
        mask = (nearest == prism_id) & ~border
        gp = float(np.mean(g[-1, mask]))
        spins[index] = 2.0 * gp - 1.0

    r_bins = np.linspace(0.5, 5.5, 11)
    r_centers = 0.5 * (r_bins[:-1] + r_bins[1:])
    r_axis = np.concatenate(([0.0], r_centers))
    c_r = np.zeros(len(r_axis), dtype=float)
    c_r[0] = 1.0

    if len(spins) >= 2:
        centered_spins = spins - np.mean(spins)
        variance = float(np.mean(centered_spins**2))
        if variance > 0:
            distances = pdist(centers * eps) / (prism_dist * eps)
            pair_i, pair_j = np.triu_indices(len(spins), k=1)
            pair_products = (
                centered_spins[pair_i] * centered_spins[pair_j] / variance
            )
            for index, (lower, upper) in enumerate(
                zip(r_bins[:-1], r_bins[1:]), start=1
            ):
                in_bin = (distances >= lower) & (distances < upper)
                if np.any(in_bin):
                    c_r[index] = float(np.mean(pair_products[in_bin]))

    return spins, r_axis, c_r


def analyze_rd_stability_and_dispersion(eps=0.9, dt=0.01, save_path=None):
    c1, c2, c4, c5, c7, c8 = -0.04, -0.056, -0.05, 0.0, 0.016, -0.03
    cu, cv, cw = 0.02, 0.025, 0.06
    Du, Dv, Dw = 1.125, 1.125, 13.5
    mu_w = Dw * dt / (eps**2)
    G_nyquist = 1.0 - dt * (cw + 12.0 * Dw / (eps**2))
    print("=== 1. Von Neumann High-Frequency Stability ===")
    print(f"Diffusion number mu_w = Dw*dt/eps^2 = {mu_w:.5f} (Stability limit: 1/6 = {1/6:.5f})")
    print(f"3D Nyquist w-mode factor G_w(k_Nyq) = {G_nyquist:.5f} (Stable if |G_w(k_Nyq)| <= 1.0)")

    J_react = np.array([[-cu, c1, c2], [c4, -cv, c5], [c7, c8, -cw]])
    D_diag = np.array([Du, Dv, Dw])

    k_turing = np.linspace(0.0, 0.35, 1000)
    growth_rate_sigma = np.empty_like(k_turing)
    for index, k in enumerate(k_turing):
        lam_1d = -(4.0 / eps**2) * np.sin(k * eps / 2.0) ** 2
        J_k = J_react + np.diag(D_diag * lam_1d)
        growth_rate_sigma[index] = np.max(np.real(np.linalg.eigvals(J_k)))

    k_peak = k_turing[np.argmax(growth_rate_sigma)]
    sigma_peak = growth_rate_sigma.max()
    wavelength = 2 * np.pi / k_peak
    print("\n=== 2. Turing Dispersion & Pattern Wavelength ===")
    print(f"Fastest-growing wavenumber k_peak    = {k_peak:.4f} rad/unit")
    print(f"Peak growth rate sigma_max           = {sigma_peak:.6f} per time unit")
    print(f"Predicted stripe wavelength Lambda  = {wavelength:.1f} spatial units")

    k_vals = np.linspace(0.0, np.pi / eps, 1000)
    lam_3d = -(12.0 / eps**2) * np.sin(k_vals * eps / 2.0) ** 2
    spectral_radius_3d = np.empty_like(k_vals)
    amplification_w = np.empty_like(k_vals)
    for index, lam in enumerate(lam_3d):
        J_k = J_react + np.diag(D_diag * lam)
        amplification_matrix = np.eye(3) + dt * J_k
        spectral_radius_3d[index] = np.max(
            np.abs(np.linalg.eigvals(amplification_matrix))
        )
        amplification_w[index] = abs(1.0 + dt * (-cw + Dw * lam))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 4.5))
    ax1.plot(k_turing, growth_rate_sigma, "b-", lw=2, label=r"$\sigma_{\max}(k)$")
    ax1.axhline(0.0, color="r", linestyle="--", label=r"$\sigma = 0$")
    ax1.fill_between(
        k_turing,
        0.0,
        growth_rate_sigma,
        where=growth_rate_sigma > 0.0,
        interpolate=True,
        color="tab:orange",
        alpha=0.25,
        label="Unstable Turing band",
    )
    ax1.axvline(
        k_peak,
        color="g",
        linestyle=":",
        label=rf"$k_{{peak}}={k_peak:.3f}$, $\Lambda={wavelength:.1f}$",
    )
    ax1.set_xlim(0.0, 0.35)
    ax1.set_title("Turing dispersion (1D wave mode)")
    ax1.set_xlabel("Wavenumber k (rad/unit)")
    ax1.set_ylabel(r"Growth rate $\max \operatorname{Re}(\lambda(J_k))$")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.plot(k_vals, spectral_radius_3d, "k-", lw=1.8, label=r"$\rho(G_{3D}(k))$")
    ax2.plot(
        k_vals,
        amplification_w,
        color="tab:blue",
        linestyle="--",
        lw=1.3,
        label=r"$|G_w(k)|$",
    )
    ax2.axhline(1.0, color="r", linestyle="--", label=r"Stability threshold $|G|=1$")
    ax2.axvline(np.pi / eps, color="0.5", linestyle=":", label="3D Nyquist")
    ax2.scatter(
        k_vals[-1],
        abs(G_nyquist),
        color="tab:orange",
        zorder=3,
        label=rf"$|G_w(k_{{\mathrm{{Nyq}}}})|={abs(G_nyquist):.3f}$",
    )
    ax2.set_xlim(0.0, np.pi / eps)
    ax2.set_title("3D Von Neumann stability (diagonal mode)")
    ax2.set_xlabel("Wavenumber k (rad/unit)")
    ax2.set_ylabel(r"Amplification magnitude $\rho(G_{3D}(k))$")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    plt.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return k_vals, spectral_radius_3d, k_peak, wavelength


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


def build_3d_prism_bloch_laplacian(
    k_vec, hp_layers, nx_c=18, ny_c=16, nz=10, eps=1.6, border_T=2.2
):
    """Build the no-flux 3D finite-difference Laplacian with Bloch-periodic sides."""
    k_vec = np.asarray(k_vec, dtype=float)
    if k_vec.shape != (2,):
        raise ValueError("k_vec must contain two reciprocal-space components")
    if nx_c < 2 or ny_c < 2 or nz < 1:
        raise ValueError("nx_c and ny_c must be at least 2 and nz must be positive")
    if eps <= 0 or border_T < 0:
        raise ValueError("eps must be positive and border_T must be non-negative")
    if not 1 <= hp_layers <= nz:
        raise ValueError("hp_layers must be between 1 and nz")

    a1_vox = np.array([nx_c, 0], dtype=float)
    a2_vox = np.array([nx_c // 2, ny_c], dtype=float)
    a1 = eps * a1_vox
    a2 = eps * a2_vox
    phase_east = np.exp(1j * np.dot(k_vec, a1))
    phase_west = np.conjugate(phase_east)
    phase_north_a2 = np.exp(1j * np.dot(k_vec, a2))
    phase_north_a2_minus_a1 = np.exp(1j * np.dot(k_vec, a2 - a1))

    x_grid, y_grid = np.meshgrid(np.arange(nx_c), np.arange(ny_c))
    center = np.array([nx_c / 2.0, ny_c / 2.0])
    image_centers = np.array(
        [
            center + m1 * a1_vox + m2 * a2_vox
            for m1 in (-1, 0, 1)
            for m2 in (-1, 0, 1)
        ]
    )
    distances = np.sqrt(
        (x_grid[:, :, None] - image_centers[None, None, :, 0]) ** 2
        + (y_grid[:, :, None] - image_centers[None, None, :, 1]) ** 2
    )
    nearest_two = np.partition(distances, 1, axis=2)[:, :, :2]
    is_border = (nearest_two[:, :, 1] - nearest_two[:, :, 0]) < border_T
    z_max = np.where(is_border, hp_layers, nz)

    active = np.arange(nz)[:, None, None] < z_max[None, :, :]
    active_id = np.full((nz, ny_c, nx_c), -1, dtype=np.int64)
    active_coords = np.argwhere(active)
    active_id[active] = np.arange(len(active_coords), dtype=np.int64)

    rows = []
    cols = []
    values = []
    inv_eps2 = 1.0 / eps**2

    for row, (z, y, x) in enumerate(active_coords):
        neighbors = []
        if x + 1 < nx_c:
            neighbors.append((z, y, x + 1, 1.0 + 0.0j))
        else:
            neighbors.append((z, y, 0, phase_east))
        if x > 0:
            neighbors.append((z, y, x - 1, 1.0 + 0.0j))
        else:
            neighbors.append((z, y, nx_c - 1, phase_west))

        if y + 1 < ny_c:
            neighbors.append((z, y + 1, x, 1.0 + 0.0j))
        elif x >= nx_c // 2:
            neighbors.append((z, 0, x - nx_c // 2, phase_north_a2))
        else:
            neighbors.append(
                (z, 0, x + nx_c // 2, phase_north_a2_minus_a1)
            )
        if y > 0:
            neighbors.append((z, y - 1, x, 1.0 + 0.0j))
        elif x < nx_c // 2:
            neighbors.append(
                (z, ny_c - 1, x + nx_c // 2, np.conjugate(phase_north_a2))
            )
        else:
            neighbors.append(
                (
                    z,
                    ny_c - 1,
                    x - nx_c // 2,
                    np.conjugate(phase_north_a2_minus_a1),
                )
            )

        if z + 1 < z_max[y, x]:
            neighbors.append((z + 1, y, x, 1.0 + 0.0j))
        if z > 0:
            neighbors.append((z - 1, y, x, 1.0 + 0.0j))

        degree = 0
        for z_n, y_n, x_n, phase in neighbors:
            if z_n >= z_max[y_n, x_n]:
                continue
            col = active_id[z_n, y_n, x_n]
            rows.append(row)
            cols.append(col)
            values.append(phase * inv_eps2)
            degree += 1
        rows.append(row)
        cols.append(row)
        values.append(-degree * inv_eps2)

    L_bloch = sparse.csc_matrix(
        (np.asarray(values, dtype=np.complex128), (rows, cols)),
        shape=(len(active_coords), len(active_coords)),
        dtype=np.complex128,
    )
    L_bloch.sum_duplicates()
    return L_bloch, a1, a2


def _fractional_hex_bz_path(n_k_seg):
    if n_k_seg < 1:
        raise ValueError("n_k_seg must be positive")
    gamma = np.array([0.0, 0.0])
    point_m = np.array([0.0, 0.5])
    point_k = np.array([1.0 / 3.0, 2.0 / 3.0])
    t = np.arange(n_k_seg, dtype=float) / n_k_seg
    first_segment = gamma + t[:, None] * (point_m - gamma)
    second_t = np.linspace(0.0, 1.0, n_k_seg + 1)
    second_segment = point_m + second_t[:, None] * (point_k - point_m)
    fractions = np.vstack((first_segment, second_segment))
    path_s = np.concatenate((t, 1.0 + second_t))
    return fractions, path_s


def _reaction_jacobian():
    return np.array(
        [
            [-RD_PARAMS["cu"], RD_PARAMS["c1"], RD_PARAMS["c2"]],
            [RD_PARAMS["c4"], -RD_PARAMS["cv"], RD_PARAMS["c5"]],
            [RD_PARAMS["c7"], RD_PARAMS["c8"], -RD_PARAMS["cw"]],
        ],
        dtype=float,
    )


def _growth_rates(j_react, diffusion, laplacian_eigenvalues):
    return np.asarray(
        [
            np.max(
                np.real(
                    np.linalg.eigvals(
                        j_react + np.diag(diffusion * eigenvalue)
                    )
                )
            )
            for eigenvalue in laplacian_eigenvalues
        ],
        dtype=float,
    )


def _hex_laplacian_eigenvalues(k_vectors, d_scale):
    e1 = np.array([d_scale, 0.0])
    e2 = np.array([d_scale / 2.0, d_scale * np.sqrt(3.0) / 2.0])
    neighbor_vectors = np.array([e1, e2, e2 - e1], dtype=float)
    phase = np.asarray(k_vectors) @ neighbor_vectors.T
    return -4.0 * np.sum(np.sin(phase / 2.0) ** 2, axis=1)


def analyze_3d_bloch_trench_dispersion(
    nx_c=18,
    ny_c=16,
    nz=10,
    eps=1.6,
    dt=0.02,
    border_T=2.2,
    hp_curves=(10, 5, 3, 2, 1),
    n_k_seg=12,
    save_path=None,
):
    """Compare trenched 3D Bloch bands with the reduced hexagonal dRD model."""
    if eps <= 0 or dt <= 0:
        raise ValueError("eps and dt must be positive")
    if nz < 1:
        raise ValueError("nz must be positive")
    mu_w = RD_PARAMS["Dw"] * dt / eps**2
    flat_slab_stable = bool(mu_w <= 1.0 / 6.0)

    a1 = np.array([eps * nx_c, 0.0])
    a2 = np.array([eps * (nx_c // 2), eps * ny_c])
    b1 = (2.0 * np.pi / a1[0]) * np.array(
        [1.0, -a1[0] / (2.0 * a2[1])]
    )
    b2 = (2.0 * np.pi / a2[1]) * np.array([0.0, 1.0])
    fractions, path_s = _fractional_hex_bz_path(n_k_seg)
    k_path = fractions[:, :1] * b1 + fractions[:, 1:] * b2

    j_react = _reaction_jacobian()
    diffusion_3d = np.array(
        [RD_PARAMS["Du"], RD_PARAMS["Dv"], RD_PARAMS["Dw"]], dtype=float
    )
    d_scale = DRD_PARAMS["d_scale"]
    b1_drd = (2.0 * np.pi / d_scale) * np.array(
        [1.0, -1.0 / np.sqrt(3.0)]
    )
    b2_drd = (2.0 * np.pi / d_scale) * np.array(
        [0.0, 2.0 / np.sqrt(3.0)]
    )
    k_path_drd = fractions[:, :1] * b1_drd + fractions[:, 1:] * b2_drd
    lambda_hex = _hex_laplacian_eigenvalues(k_path_drd, d_scale)
    diffusion_drd = np.array(
        [DRD_PARAMS["Du_d"], DRD_PARAMS["Dv_d"], DRD_PARAMS["Dw_d"]],
        dtype=float,
    )
    sigma_drd = _growth_rates(j_react, diffusion_drd, lambda_hex)

    curve_results = {}
    for hp_layers in hp_curves:
        eigenvalue_0 = np.empty(len(k_path), dtype=float)
        eigenvalue_1 = np.empty(len(k_path), dtype=float)
        for index, k_vec in enumerate(k_path):
            L_bloch, _, _ = build_3d_prism_bloch_laplacian(
                k_vec,
                hp_layers,
                nx_c=nx_c,
                ny_c=ny_c,
                nz=nz,
                eps=eps,
                border_T=border_T,
            )
            eigenvalues = eigsh(
                L_bloch, k=2, sigma=1e-4, which="LM", return_eigenvectors=False
            )
            eigenvalues = np.sort(np.real(eigenvalues))[::-1]
            eigenvalue_0[index], eigenvalue_1[index] = eigenvalues
        curve_results[hp_layers] = {
            "lambda_0": eigenvalue_0,
            "lambda_1": eigenvalue_1,
            "sigma_0": _growth_rates(j_react, diffusion_3d, eigenvalue_0),
        }

    all_hp_layers = np.arange(1, nz + 1, dtype=int)
    hp_ratio = all_hp_layers / nz
    lambda_0_k = np.empty(nz, dtype=float)
    lambda_1_k = np.empty(nz, dtype=float)
    lambda_min_k = np.empty(nz, dtype=float)
    gershgorin_ratio = np.empty(nz, dtype=float)
    for index, hp_layers in enumerate(all_hp_layers):
        if hp_layers in curve_results:
            lambda_0_k[index] = curve_results[hp_layers]["lambda_0"][-1]
            lambda_1_k[index] = curve_results[hp_layers]["lambda_1"][-1]
            L_bloch, _, _ = build_3d_prism_bloch_laplacian(
                k_path[-1],
                hp_layers,
                nx_c=nx_c,
                ny_c=ny_c,
                nz=nz,
                eps=eps,
                border_T=border_T,
            )
        else:
            L_bloch, _, _ = build_3d_prism_bloch_laplacian(
                k_path[-1],
                hp_layers,
                nx_c=nx_c,
                ny_c=ny_c,
                nz=nz,
                eps=eps,
                border_T=border_T,
            )
            eigenvalues = eigsh(
                L_bloch, k=2, sigma=1e-4, which="LM", return_eigenvectors=False
            )
            eigenvalues = np.sort(np.real(eigenvalues))[::-1]
            lambda_0_k[index], lambda_1_k[index] = eigenvalues
        lambda_min_k[index] = float(
            np.real(
                eigsh(
                    L_bloch, k=1, which="SA", return_eigenvectors=False
                )[0]
            )
        )
        gershgorin_ratio[index] = abs(lambda_min_k[index]) / (12.0 / eps**2)

    gershgorin_valid = bool(np.all(gershgorin_ratio <= 1.0 + 1e-10))
    if not gershgorin_valid:
        raise RuntimeError("The Bloch Laplacian violates the Gershgorin bound")

    k_eff_k = np.sqrt(np.maximum(-lambda_0_k, 0.0))
    du_eff = (-lambda_0_k / 9.0) * RD_PARAMS["Du"]
    spectral_gap = np.divide(
        np.abs(lambda_1_k),
        np.abs(lambda_0_k),
        out=np.full_like(lambda_0_k, np.inf),
        where=np.abs(lambda_0_k) > 0.0,
    )

    print(
        f"Flat-slab mu_w = {mu_w:.5f} "
        f"(limit 1/6 = {1.0 / 6.0:.5f}; stable = {flat_slab_stable})"
    )
    print("hp/h     k_eff(K)    Du_eff         |lam1/lam0|  Gershgorin")
    for index, hp_layers in enumerate(all_hp_layers):
        print(
            f"{hp_ratio[index]:.1f}     {k_eff_k[index]:.6f}    "
            f"{du_eff[index]:.6e}   {spectral_gap[index]:.6e}   "
            f"{gershgorin_ratio[index]:.6f}"
        )

    fig, (ax_dispersion, ax_diffusion, ax_gap) = plt.subplots(
        1, 3, figsize=(18, 4.8)
    )
    colors = plt.get_cmap("viridis")(np.linspace(0.08, 0.9, len(hp_curves)))
    for color, hp_layers in zip(colors, hp_curves):
        sigma_0 = curve_results[hp_layers]["sigma_0"]
        ax_dispersion.plot(
            path_s,
            sigma_0,
            color=color,
            lw=1.8,
            label=rf"$h_p/h={hp_layers / nz:.1f}$",
        )
        ax_dispersion.fill_between(
            path_s,
            0.0,
            sigma_0,
            where=sigma_0 > 0.0,
            interpolate=True,
            color="tab:orange",
            alpha=0.08,
        )
    ax_dispersion.plot(
        path_s, sigma_drd, "k--", lw=1.8, label="2D dRD"
    )
    ax_dispersion.axhline(0.0, color="0.4", linestyle=":", lw=1.0)
    ax_dispersion.set_xticks(
        [0.0, 1.0, 2.0],
        ["Uniform\n(wide)", "Stripes\n(~1.7 scales)", "Alternating\n(~1.5 scales)"],
    )
    ax_dispersion.set_xlabel("Pattern wave size (wide -> scale-by-scale)")
    ax_dispersion.set_ylabel(r"Growth rate $\sigma_0$")
    ax_dispersion.set_title("1. Which pattern size grows fastest?")
    ax_dispersion.legend(fontsize=8)
    ax_dispersion.grid(True, alpha=0.25)

    ax_diffusion.plot(hp_ratio, du_eff, "o-", color="tab:blue")
    ax_diffusion.axhline(
        DRD_PARAMS["Du_d"],
        color="black",
        linestyle="--",
        label=rf"Paper dRD $D_u^d={DRD_PARAMS['Du_d']:.5f}$",
    )
    ax_diffusion.set_xlabel(r"Relative trench height $h_p/h$")
    ax_diffusion.set_ylabel(r"Effective inter-scale diffusion $D_u^{\mathrm{eff}}$")
    ax_diffusion.set_title("2. How fast chemicals leak between scales")
    ax_diffusion.grid(True, alpha=0.25)
    ax_diffusion.legend()

    ax_gap.semilogy(
        hp_ratio, np.abs(lambda_0_k), "o-", label=r"Between scales ($|\lambda_0|$)"
    )
    ax_gap.semilogy(
        hp_ratio, np.abs(lambda_1_k), "s-", label=r"Inside 1 scale ($|\lambda_1|$)"
    )
    ax_gap.set_xlabel(r"Relative trench height $h_p/h$")
    ax_gap.set_ylabel("Mixing rate (Laplacian eigenvalue)")
    ax_gap.set_title("3. Inside-scale vs. between-scale mixing")
    ax_gap.grid(True, which="both", alpha=0.25)
    ax_gap.legend(loc="lower right")
    ax_gap.text(
        0.04,
        0.78,
        rf"3D stability bound: $\max|\lambda_{{\min}}|/(12/\epsilon^2)"
        rf"={np.max(gershgorin_ratio):.4f}\leq 1$",
        transform=ax_gap.transAxes,
        va="top",
        fontsize=8.5,
        bbox=dict(facecolor="white", alpha=0.88, edgecolor="0.8"),
    )
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()

    return {
        "path_s": path_s,
        "k_path": k_path,
        "fractions": fractions,
        "hp_layers": all_hp_layers,
        "hp_ratio": hp_ratio,
        "lambda_0": lambda_0_k,
        "lambda_1": lambda_1_k,
        "lambda_min": lambda_min_k,
        "k_eff": k_eff_k,
        "Du_eff": du_eff,
        "spectral_gap": spectral_gap,
        "gershgorin_ratio": gershgorin_ratio,
        "gershgorin_valid": gershgorin_valid,
        "mu_w": mu_w,
        "flat_slab_stable": flat_slab_stable,
        "curves": curve_results,
        "lambda_hex_drd": lambda_hex,
        "sigma_drd": sigma_drd,
        "figure": fig,
    }


def analyze_drd_stability_and_dispersion(dt_d=None, d_scale=None, save_path=None):
    """Plot dRD Turing dispersion and the hexagonal Von Neumann spectrum."""
    if dt_d is None:
        dt_d = DRD_PARAMS["dt_d"]
    if d_scale is None:
        d_scale = DRD_PARAMS["d_scale"]
    if dt_d <= 0 or d_scale <= 0:
        raise ValueError("dt_d and d_scale must be positive")

    fractions, path_s = _fractional_hex_bz_path(100)
    b1 = (2.0 * np.pi / d_scale) * np.array(
        [1.0, -1.0 / np.sqrt(3.0)]
    )
    b2 = (2.0 * np.pi / d_scale) * np.array(
        [0.0, 2.0 / np.sqrt(3.0)]
    )
    k_path = fractions[:, :1] * b1 + fractions[:, 1:] * b2
    lambda_hex = _hex_laplacian_eigenvalues(k_path, d_scale)

    j_react = _reaction_jacobian()
    diffusion_drd = np.array(
        [DRD_PARAMS["Du_d"], DRD_PARAMS["Dv_d"], DRD_PARAMS["Dw_d"]],
        dtype=float,
    )
    growth_rate_sigma = _growth_rates(j_react, diffusion_drd, lambda_hex)
    spectral_radius = np.empty(len(lambda_hex), dtype=float)
    amplification_w = np.empty(len(lambda_hex), dtype=float)
    for index, eigenvalue in enumerate(lambda_hex):
        j_k = j_react + np.diag(diffusion_drd * eigenvalue)
        amplification = np.eye(3) + dt_d * j_k
        spectral_radius[index] = np.max(np.abs(np.linalg.eigvals(amplification)))
        amplification_w[index] = abs(
            1.0
            + dt_d
            * (-RD_PARAMS["cw"] + DRD_PARAMS["Dw_d"] * eigenvalue)
        )

    cfl_w = DRD_PARAMS["Dw_d"] * dt_d
    cfl_limit = 2.0 / 9.0
    g_w_k = 1.0 - dt_d * (
        RD_PARAMS["cw"] + 9.0 * DRD_PARAMS["Dw_d"]
    )
    dt_max = 2.0 / (
        RD_PARAMS["cw"] + 9.0 * DRD_PARAMS["Dw_d"]
    )
    k_eff_k = np.sqrt(
        9.0 * DRD_PARAMS["Du_d"] / RD_PARAMS["Du"]
    )
    sigma_k = growth_rate_sigma[-1]
    dominant_wavelength_scales = 1.5

    print("=== Hexagonal dRD stability and dispersion ===")
    print(
        f"Hexagonal CFL mu_w^d = Dw_d*dt_d = {cfl_w:.5f} "
        f"(limit 2/9 = {cfl_limit:.5f})"
    )
    print(f"G_w(K) = {g_w_k:+.5f}")
    print(f"Maximum stable dt_d = {dt_max:.5f}")
    print(f"Equivalent 3D wavenumber k_eff(K) = {k_eff_k:.4f}")
    print(f"Turing growth rate sigma(K) = {sigma_k:.6f}")
    print(
        f"Dominant wavelength Lambda_K = {dominant_wavelength_scales:.1f} "
        "scales"
    )

    fig, (ax_dispersion, ax_stability) = plt.subplots(
        1, 2, figsize=(13, 4.5)
    )
    ax_dispersion.plot(
        path_s, growth_rate_sigma, color="tab:blue", lw=2.0
    )
    ax_dispersion.fill_between(
        path_s,
        0.0,
        growth_rate_sigma,
        where=growth_rate_sigma > 0.0,
        interpolate=True,
        color="tab:orange",
        alpha=0.25,
    )
    ax_dispersion.axhline(0.0, color="0.35", linestyle="--")
    ax_dispersion.scatter(
        path_s[-1],
        sigma_k,
        color="tab:orange",
        zorder=3,
        label=rf"Tightest alternation: $\sigma={sigma_k:.4g}$",
    )
    ax_dispersion.set_xticks(
        [0.0, 1.0, 2.0],
        ["Uniform\n(wide)", "Stripes\n(~1.7 scales)", "Alternating\n(~1.5 scales)"],
    )
    ax_dispersion.set_xlabel("Pattern wave size (wide -> scale-by-scale)")
    ax_dispersion.set_ylabel(r"Growth rate $\sigma_{\max}$")
    ax_dispersion.set_title("2D dRD: fastest-growing scale pattern")
    ax_dispersion.grid(True, alpha=0.25)
    ax_dispersion.legend()

    ax_stability.plot(
        path_s,
        spectral_radius,
        color="black",
        lw=1.8,
        label=r"Max amplification $\rho(G_{\mathrm{dRD}})$",
    )
    ax_stability.plot(
        path_s,
        amplification_w,
        color="tab:blue",
        linestyle="--",
        lw=1.5,
        label=r"Fast diffuser $|G_w|$",
    )
    ax_stability.axhline(
        1.0, color="tab:red", linestyle="--", label=r"Stability limit $|G|=1$"
    )
    ax_stability.scatter(
        path_s[-1],
        abs(g_w_k),
        color="tab:orange",
        zorder=3,
        label=rf"$|G_w(\mathrm{{alt}})|={abs(g_w_k):.3f}$",
    )
    ax_stability.set_xticks(
        [0.0, 1.0, 2.0],
        ["Uniform\n(wide)", "Stripes\n(~1.7 scales)", "Alternating\n(~1.5 scales)"],
    )
    ax_stability.set_xlabel("Pattern wave size (wide -> scale-by-scale)")
    ax_stability.set_ylabel("Amplification magnitude per step")
    ax_stability.set_title(rf"2D dRD numerical stability ($\Delta t_d={dt_d:g}$)")
    ax_stability.grid(True, alpha=0.25)
    ax_stability.legend()
    fig.tight_layout()
    if save_path is not None:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(save_path, dpi=200, bbox_inches="tight")
    plt.show()
    return path_s, lambda_hex, growth_rate_sigma, spectral_radius
