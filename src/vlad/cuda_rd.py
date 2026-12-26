import os
import site

# 0. Auto-configure CUDA headers for CuPy in a fresh notebook
for sp in site.getsitepackages():
    cuda_inc = os.path.join(sp, "nvidia", "cuda_runtime", "include")
    if os.path.exists(cuda_inc):
        os.environ["CUDA_PATH"] = os.path.join(sp, "nvidia", "cuda_runtime")
        os.environ["CPATH"] = (cuda_inc + ":" + os.environ.get("CPATH", "")).strip(":")
        break

import cupy as cp
import numpy as np

from src.shared.parameters import PRISM_INIT, RD_PARAMS


def get_gpu_name() -> str:
    """Return the name of the active CUDA device."""
    name = cp.cuda.runtime.getDeviceProperties(cp.cuda.Device().id)["name"]
    return name.decode() if isinstance(name, bytes) else str(name)


rd_fast_kernel = cp.RawKernel(
    r"""
extern "C" __global__
void rd_step_fast(const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ w,
                  float* __restrict__ u_out, float* __restrict__ v_out, float* __restrict__ w_out,
                  float* __restrict__ diff_out, int nx, int ny, int nz,
                  float inv_eps2, float dt, int compute_diff)
{
    __shared__ float s_u[18][18];
    __shared__ float s_v[18][18];
    __shared__ float s_w[18][18];

    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x = blockIdx.x * 16 + tx;
    int y = blockIdx.y * 16 + ty;
    int z = blockIdx.z;

    int xp = (x < nx) ? x : (x - nx);
    int yp = (y < ny) ? y : (y - ny);

    int plane = ny * nx;
    int idx = z * plane + yp * nx + xp;

    float uc = u[idx], vc = v[idx], wc = w[idx];
    s_u[ty + 1][tx + 1] = uc;
    s_v[ty + 1][tx + 1] = vc;
    s_w[ty + 1][tx + 1] = wc;

    if (tx == 0) {
        int x_west = (xp == 0) ? (nx - 1) : (xp - 1);
        int h_idx = z * plane + yp * nx + x_west;
        s_u[ty + 1][0] = u[h_idx];
        s_v[ty + 1][0] = v[h_idx];
        s_w[ty + 1][0] = w[h_idx];
    }
    if (tx == 15 || x == nx - 1) {
        int x_east = (xp == nx - 1) ? 0 : (xp + 1);
        int h_idx = z * plane + yp * nx + x_east;
        s_u[ty + 1][tx + 2] = u[h_idx];
        s_v[ty + 1][tx + 2] = v[h_idx];
        s_w[ty + 1][tx + 2] = w[h_idx];
    }
    if (ty == 0) {
        int y_south = (yp == 0) ? (ny - 1) : (yp - 1);
        int h_idx = z * plane + y_south * nx + xp;
        s_u[0][tx + 1] = u[h_idx];
        s_v[0][tx + 1] = v[h_idx];
        s_w[0][tx + 1] = w[h_idx];
    }
    if (ty == 15 || y == ny - 1) {
        int y_north = (yp == ny - 1) ? 0 : (yp + 1);
        int h_idx = z * plane + y_north * nx + xp;
        s_u[ty + 2][tx + 1] = u[h_idx];
        s_v[ty + 2][tx + 1] = v[h_idx];
        s_w[ty + 2][tx + 1] = w[h_idx];
    }

    __syncthreads();

    if (x >= nx || y >= ny) return;

    int z_bot = (z == 0)      ? 0        : (z - 1);
    int z_top = (z == nz - 1) ? (nz - 1) : (z + 1);
    int idx_b = z_bot * plane + yp * nx + xp;
    int idx_t = z_top * plane + yp * nx + xp;

    float lap_u = (s_u[ty+1][tx] + s_u[ty+1][tx+2] + s_u[ty][tx+1] + s_u[ty+2][tx+1] + u[idx_b] + u[idx_t] - 6.0f * uc) * inv_eps2;
    float lap_v = (s_v[ty+1][tx] + s_v[ty+1][tx+2] + s_v[ty][tx+1] + s_v[ty+2][tx+1] + v[idx_b] + v[idx_t] - 6.0f * vc) * inv_eps2;
    float lap_w = (s_w[ty+1][tx] + s_w[ty+1][tx+2] + s_w[ty][tx+1] + s_w[ty+2][tx+1] + w[idx_b] + w[idx_t] - 6.0f * wc) * inv_eps2;

    float F = fminf(fmaxf(-0.04f  * vc - 0.056f * wc + 0.382f, 0.0f), 0.5f);
    float G = fminf(fmaxf(-0.05f  * uc               + 0.25f,  0.0f), 0.5f);
    float H = fminf(fmaxf( 0.016f * uc - 0.03f  * vc + 0.24f,  0.0f), 0.5f);

    float du = (F - 0.02f  * uc + 1.125f * lap_u) * dt;
    float dv = (G - 0.025f * vc + 1.125f * lap_v) * dt;
    float dw = (H - 0.06f  * wc + 13.5f  * lap_w) * dt;

    float unew = uc + du;
    float vnew = vc + dv;
    float wnew = wc + dw;

    u_out[idx] = unew;
    v_out[idx] = vnew;
    w_out[idx] = wnew;

    if (compute_diff) {
        diff_out[idx] = fabsf(unew - uc) + fabsf(vnew - vc) + fabsf(wnew - wc);
    }
}
""",
    "rd_step_fast",
)

rd_geom_kernel = cp.RawKernel(
    r"""
extern "C" __global__
void rd_step_geom(const float* __restrict__ u, const float* __restrict__ v, const float* __restrict__ w,
                  float* __restrict__ u_out, float* __restrict__ v_out, float* __restrict__ w_out,
                  float* __restrict__ diff_out, const int* __restrict__ z_max,
                  int nx, int ny, int nz, float inv_eps2, float dt, int compute_diff)
{
    int tx = threadIdx.x;
    int ty = threadIdx.y;

    int x = blockIdx.x * 16 + tx;
    int y = blockIdx.y * 16 + ty;
    int z = blockIdx.z;

    if (x >= nx || y >= ny || z >= nz) return;

    int idx2d = y * nx + x;
    int h_here = z_max[idx2d];

    int plane = ny * nx;
    int idx = z * plane + idx2d;

    // If this (x,y,z) voxel is in the empty air gap above h_p (z >= h_here), do not compute!
    if (z >= h_here) {
        u_out[idx] = u[idx];
        v_out[idx] = v[idx];
        w_out[idx] = w[idx];
        if (compute_diff) diff_out[idx] = 0.0f;
        return;
    }

    float uc = u[idx], vc = v[idx], wc = w[idx];

    // Periodic XY neighbor coordinates
    int x_w = (x == 0)      ? (nx - 1) : (x - 1);
    int x_e = (x == nx - 1) ? 0        : (x + 1);
    int y_s = (y == 0)      ? (ny - 1) : (y - 1);
    int y_n = (y == ny - 1) ? 0        : (y + 1);

    // Check if XY neighbors at height z are inside the skin or hit the air gap (no-flux wall)
    bool has_w = (z < z_max[y   * nx + x_w]);
    bool has_e = (z < z_max[y   * nx + x_e]);
    bool has_s = (z < z_max[y_s * nx + x  ]);
    bool has_n = (z < z_max[y_n * nx + x  ]);

    // No-flux in Z: bounded by 0 at bottom and (h_here - 1) at the local top surface!
    int z_b = (z == 0)          ? 0          : (z - 1);
    int z_t = (z == h_here - 1) ? (h_here-1) : (z + 1);

    int idx_w = z * plane + y   * nx + x_w;
    int idx_e = z * plane + y   * nx + x_e;
    int idx_s = z * plane + y_s * nx + x;
    int idx_n = z * plane + y_n * nx + x;
    int idx_b = z_b * plane + idx2d;
    int idx_t = z_t * plane + idx2d;

    // If a neighbor is outside the domain (in the inter-scale trench), use center value (no-flux)
    float uw = has_w ? u[idx_w] : uc;
    float ue = has_e ? u[idx_e] : uc;
    float us = has_s ? u[idx_s] : uc;
    float un = has_n ? u[idx_n] : uc;

    float vw = has_w ? v[idx_w] : vc;
    float ve = has_e ? v[idx_e] : vc;
    float vs = has_s ? v[idx_s] : vc;
    float vn = has_n ? v[idx_n] : vc;

    float ww = has_w ? w[idx_w] : wc;
    float we = has_e ? w[idx_e] : wc;
    float ws = has_s ? w[idx_s] : wc;
    float wn = has_n ? w[idx_n] : wc;

    // 7-point stencil Laplacian
    float lap_u = (uw + ue + us + un + u[idx_b] + u[idx_t] - 6.0f * uc) * inv_eps2;
    float lap_v = (vw + ve + vs + vn + v[idx_b] + v[idx_t] - 6.0f * vc) * inv_eps2;
    float lap_w = (ww + we + ws + wn + w[idx_b] + w[idx_t] - 6.0f * wc) * inv_eps2;

    // Reaction terms F, G, H
    float F = fminf(fmaxf(-0.04f  * vc - 0.056f * wc + 0.382f, 0.0f), 0.5f);
    float G = fminf(fmaxf(-0.05f  * uc               + 0.25f,  0.0f), 0.5f);
    float H = fminf(fmaxf( 0.016f * uc - 0.03f  * vc + 0.24f,  0.0f), 0.5f);

    float du = (F - 0.02f  * uc + 1.125f * lap_u) * dt;
    float dv = (G - 0.025f * vc + 1.125f * lap_v) * dt;
    float dw = (H - 0.06f  * wc + 13.5f  * lap_w) * dt;

    float unew = uc + du;
    float vnew = vc + dv;
    float wnew = wc + dw;

    u_out[idx] = unew;
    v_out[idx] = vnew;
    w_out[idx] = wnew;

    if (compute_diff) {
        diff_out[idx] = fabsf(unew - uc) + fabsf(vnew - vc) + fabsf(wnew - wc);
    }
}
""",
    "rd_step_geom",
)


def build_hexagonal_skin_geometry(
    nx, ny, nz, hp_ratio=0.3, prism_dist=18.0, border_T=2.2, seed=42
):
    """Builds the 3D hexagonal prism lattice from Fig 2D:

    - Inside each hexagon: height is h = nz
    - In the border of width T between hexagons: height is h_p = int(round(nz *
    hp_ratio))
    """
    hp_layers = max(1, int(round(nz * hp_ratio)))

    dx = prism_dist
    dy = prism_dist * np.sqrt(3) / 2.0

    cx_list, cy_list, color_list = [], [], []
    rng = np.random.default_rng(seed)
    row = 0
    for y in np.arange(-prism_dist, ny + prism_dist, dy):
        offset = (dx / 2.0) if (row % 2 == 1) else 0.0
        for x in np.arange(-prism_dist, nx + prism_dist, dx):
            cx_list.append(x + offset)
            cy_list.append(y)
            color_list.append(rng.choice([True, False]))
        row += 1

    cx = cp.array(cx_list, dtype=cp.float32)
    cy = cp.array(cy_list, dtype=cp.float32)
    colors = cp.array(color_list, dtype=cp.bool_)

    gy, gx = cp.meshgrid(
        cp.arange(ny, dtype=cp.float32),
        cp.arange(nx, dtype=cp.float32),
        indexing="ij",
    )

    dist = cp.sqrt(
        (gx[:, :, None] - cx[None, None, :]) ** 2
        + (gy[:, :, None] - cy[None, None, :]) ** 2
    )

    sorted_idx = cp.argsort(dist, axis=2)
    nearest_id = sorted_idx[:, :, 0]

    d1 = cp.take_along_axis(dist, sorted_idx[:, :, 0:1], axis=2)[:, :, 0]
    d2 = cp.take_along_axis(dist, sorted_idx[:, :, 1:2], axis=2)[:, :, 0]

    is_border = (d2 - d1) < border_T
    z_max = cp.where(is_border, hp_layers, nz).astype(cp.int32)
    is_green_prism = colors[nearest_id]

    return z_max, is_green_prism, is_border, hp_layers, nearest_id


def build_hexagonal_skin_geometry_np(
    nx, ny, nz, hp_ratio=0.3, prism_dist=18.0, border_T=2.2, seed=42
):
    """Build the hexagonal skin geometry and return NumPy arrays."""
    geometry = build_hexagonal_skin_geometry(
        nx,
        ny,
        nz,
        hp_ratio=hp_ratio,
        prism_dist=prism_dist,
        border_T=border_T,
        seed=seed,
    )
    z_max, is_green, is_border, hp_layers, nearest_id = geometry
    return (
        cp.asnumpy(z_max),
        cp.asnumpy(is_green),
        cp.asnumpy(is_border),
        hp_layers,
        cp.asnumpy(nearest_id),
    )


def make_uniform_initial_condition(nx, ny, nz, seed=42):
    """Create a noisy, spatially uniform state at the RD homogeneous equilibrium."""
    cp.random.seed(seed)
    shape = (nz, ny, nx)
    u = cp.full(shape, RD_PARAMS["u0"], dtype=cp.float32)
    v = cp.full(shape, RD_PARAMS["v0"], dtype=cp.float32)
    w = cp.full(shape, RD_PARAMS["w0"], dtype=cp.float32)
    u *= 1.0 + cp.random.uniform(-0.01, 0.01, size=shape, dtype=cp.float32)
    v *= 1.0 + cp.random.uniform(-0.01, 0.01, size=shape, dtype=cp.float32)
    w *= 1.0 + cp.random.uniform(-0.01, 0.01, size=shape, dtype=cp.float32)
    return u, v, w


def make_paper_initial_condition(is_green, nx, ny, nz, seed=42):
    """Return the exact Fig 2A-F random green/black prism initial state."""
    cp.random.seed(seed)
    is_green = cp.asarray(is_green, dtype=cp.bool_)
    shape = (nz, ny, nx)
    green_u, green_v, green_w = PRISM_INIT["green"]
    black_u, black_v, black_w = PRISM_INIT["black"]
    u = cp.where(is_green[None, :, :], green_u, black_u).astype(cp.float32)
    v = cp.where(is_green[None, :, :], green_v, black_v).astype(cp.float32)
    w = cp.where(is_green[None, :, :], green_w, black_w).astype(cp.float32)
    u = cp.broadcast_to(u, shape).copy()
    v = cp.broadcast_to(v, shape).copy()
    w = cp.broadcast_to(w, shape).copy()
    u *= 1.0 + cp.random.uniform(-0.01, 0.01, size=shape, dtype=cp.float32)
    v *= 1.0 + cp.random.uniform(-0.01, 0.01, size=shape, dtype=cp.float32)
    w *= 1.0 + cp.random.uniform(-0.01, 0.01, size=shape, dtype=cp.float32)
    return u, v, w


def evolve_to_steady_state(
    u,
    v,
    w,
    is_border,
    hp_l,
    eps=1.6,
    dt=0.025,
    tol=6e-7,
    max_steps=60000,
    min_steps=20000,
    check_every=10000,
    verbose=False,
):
    """Evolve a 3D geometry state to steady state and return u, v, w, residual, step."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if min_steps < 0:
        raise ValueError("min_steps must be non-negative")
    if check_every < 1:
        raise ValueError("check_every must be positive")

    nz, ny, nx = u.shape
    z_max = cp.where(is_border, int(hp_l), nz).astype(cp.int32)
    u_next, v_next, w_next = cp.empty_like(u), cp.empty_like(v), cp.empty_like(w)
    diff_gpu = cp.zeros_like(u)
    inv_eps2 = cp.float32(1.0 / (eps * eps))
    block_dim = (16, 16, 1)
    grid_dim = ((nx + 15) // 16, (ny + 15) // 16, nz)
    residual = 0.0
    step = 0
    for step in range(1, max_steps + 1):
        check = 1 if (step % check_every == 0 or step == max_steps) else 0
        rd_geom_kernel(grid_dim, block_dim, (u, v, w, u_next, v_next, w_next, diff_gpu, z_max, nx, ny, nz, inv_eps2, cp.float32(dt), check))
        u, u_next = u_next, u
        v, v_next = v_next, v
        w, w_next = w_next, w
        if check:
            residual = float(cp.max(diff_gpu))
            if verbose:
                print(f"  step={step} residual={residual:.3e}")
            if step >= min_steps and residual < tol:
                break
    return u, v, w, residual, step


def _concentration_g(u, v):
    return cp.clip((v - u) / (v + u + 1e-12) + 0.5, 0.0, 1.0)


def run_flat_slab(
    nx=300,
    ny=300,
    nz=10,
    eps=1.6,
    dt=0.02,
    tol=1e-7,
    max_steps=500000,
    min_steps=20000,
    check_every=10000,
    seed=42,
    verbose=True,
):
    """Run a flat-slab control simulation and return its fields as NumPy arrays."""
    if max_steps < 1:
        raise ValueError("max_steps must be positive")
    if min_steps < 0:
        raise ValueError("min_steps must be non-negative")
    if check_every < 1:
        raise ValueError("check_every must be positive")

    u, v, w = make_uniform_initial_condition(nx, ny, nz, seed=seed)
    u_next, v_next, w_next = cp.empty_like(u), cp.empty_like(v), cp.empty_like(w)
    diff_gpu = cp.zeros_like(u)
    inv_eps2 = cp.float32(1.0 / (eps * eps))
    block_dim = (16, 16, 1)
    grid_dim = ((nx + 15) // 16, (ny + 15) // 16, nz)
    residual = 0.0
    step = 0
    if verbose:
        print(f"Flat-slab RD on {get_gpu_name()}")

    for step in range(1, max_steps + 1):
        check = 1 if (step % check_every == 0 or step == max_steps) else 0
        rd_fast_kernel(
            grid_dim,
            block_dim,
            (
                u,
                v,
                w,
                u_next,
                v_next,
                w_next,
                diff_gpu,
                nx,
                ny,
                nz,
                inv_eps2,
                cp.float32(dt),
                check,
            ),
        )
        u, u_next = u_next, u
        v, v_next = v_next, v
        w, w_next = w_next, w
        if check:
            residual = float(cp.max(diff_gpu))
            if verbose:
                print(f"  step={step} residual={residual:.3e}")
            if step >= min_steps and residual < tol:
                break

    arrays = [cp.asnumpy(field) for field in (u, v, w, _concentration_g(u, v))]
    return {
        "u": arrays[0],
        "v": arrays[1],
        "w": arrays[2],
        "g": arrays[3],
        "steps": step,
        "residual": residual,
    }


def run_geom_case(
    nx=250,
    ny=250,
    nz=10,
    hp_ratio=0.3,
    eps=1.6,
    dt=0.02,
    tol=5e-7,
    max_steps=300000,
    min_steps=20000,
    check_every=10000,
    prism_dist=18.0,
    border_T=2.2,
    init_mode="uniform",
    seed=42,
    geom_seed=42,
    verbose=True,
):
    """Run one independently initialized hexagonal-geometry RD simulation."""
    if init_mode not in ("uniform", "paper"):
        raise ValueError("init_mode must be 'uniform' or 'paper'")

    z_max, is_green, is_border, hp_layers, nearest_id = (
        build_hexagonal_skin_geometry(
            nx,
            ny,
            nz,
            hp_ratio=hp_ratio,
            prism_dist=prism_dist,
            border_T=border_T,
            seed=geom_seed,
        )
    )
    if init_mode == "uniform":
        u, v, w = make_uniform_initial_condition(nx, ny, nz, seed=seed)
    else:
        u, v, w = make_paper_initial_condition(is_green, nx, ny, nz, seed=seed)

    g_init = cp.asnumpy(_concentration_g(u, v))
    u, v, w, residual, step = evolve_to_steady_state(
        u,
        v,
        w,
        is_border,
        hp_layers,
        eps=eps,
        dt=dt,
        tol=tol,
        max_steps=max_steps,
        min_steps=min_steps,
        check_every=check_every,
        verbose=verbose,
    )
    return {
        "u": cp.asnumpy(u),
        "v": cp.asnumpy(v),
        "w": cp.asnumpy(w),
        "g": cp.asnumpy(_concentration_g(u, v)),
        "g_init": g_init,
        "z_max": cp.asnumpy(z_max),
        "is_border": cp.asnumpy(is_border),
        "nearest_id": cp.asnumpy(nearest_id),
        "hp_layers": hp_layers,
        "hp_ratio": hp_ratio,
        "steps": step,
        "residual": residual,
    }
