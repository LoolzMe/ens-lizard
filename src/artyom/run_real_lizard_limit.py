"""Closes the tuning grid of the real animal at its natural end: no short-range exchange at all (Du = Dv = 0). Needs the GPU environment.

The best short-range factor of the resolved models lay at the lower edge of the grid (1/8) even after the extension of the protocol. Halving it
again and again makes the green-black front thinner than a pixel, but the end point itself is easy: u and v then react at every pixel without any
lateral exchange, and only w spreads. w is smooth, so the sub-scale network carries it; u and v are kept on all pixels.
All three models are run there with the same 13 long-range factors, and the rows are added to runs/real_lizard/*.npz (short factor stored as 2^-20,
i.e. zero). The 169-setting files are kept in runs/real_lizard/grid_169.

Second part: the tuned settings again with finer nodes and finer pixels, because their fronts are thin (runs/real_lizard/fine_check.npz)."""
import shutil
import time
from pathlib import Path

import numpy as np

import drd_models as drd
import fast_rd
import physical_skin as ps
import real_lizard as rl
import run_real_lizard as rr
import subscale_network as sn
import thin_layer_theory as tl

ZERO = 2.0 ** -20
FINE = {"relief": (0.125, 0.5), "no_relief": (0.125, 2.0 ** -0.5)}                 # settings chosen by the cross-validation


def build(lizard, flat, across, pixel, block=1):
    skin = ps.LizardSkin(lizard, pixel=pixel, flat=flat)
    stiffness, volumes = tl.thin_layer_operator(skin.points, "wedge", inside=skin.inside)
    cells = np.where(volumes > 0, skin.cells, -1)
    network = sn.galerkin_network(stiffness, volumes, skin.x, skin.y, cells, lizard.n, 120 * np.sqrt(3) / across, block=block)
    return network, skin.cells[volumes > 0], volumes[volumes > 0]


def without_short_range(lizard, start, flat, longs, across=6, pixel=8.0):
    """(settings, 3, scales): u and v local on every pixel, w on the network; same time splitting as everywhere."""
    import cupy as cp
    import cupyx.scipy.sparse as gpu_sparse
    network, owner, volume = build(lizard, flat, across, pixel)
    p, members = drd.read_control_file("runs/A_authors_example/controlFile.txt"), len(longs)
    matrix = lambda m: gpu_sparse.csr_matrix(m.tocsr())
    import scipy.sparse as sparse
    forward, back = matrix(network.quadrature), matrix(network.quadrature.T @ sparse.diags(volume))
    mass, stiffness = matrix(network.mass), matrix(network.stiffness)
    mass_diagonal, stiffness_diagonal = (cp.asarray(m.diagonal())[:, None] for m in (network.mass, network.stiffness))
    u, v = (cp.repeat(cp.asarray(start[k][owner])[:, None], members, axis=1) for k in (0, 1))
    w = cp.repeat(cp.asarray(network.start(start)[2])[:, None], members, axis=1)
    n_steps, dt, begin = fast_rd.time_grid(p)
    q, previous = p["gdt"], w
    diffusion = cp.asarray(drd.diffusion_coefficients(p)[2] * rr.SIGMA * np.asarray(longs) / drd.rd_length_per_grid_unit(p) ** 2)[None]
    for step in range(n_steps):
        growth = float(drd.coupling_growth_factor(begin + (step + 1) * dt, p))
        here = forward @ w
        new_u = (u + dt * q * cp.clip(p["c1"] * v + p["c2"] * here + p["c3"], 0, p["maxF"])) / (1 + dt * q * p["cu"])
        new_v = (v + dt * q * cp.clip(p["c4"] * u + p["c5"] * here + p["c6"], 0, p["maxG"])) / (1 + dt * q * p["cv"])
        damping = 1 + dt * q * p["cw"]
        right = (mass @ w + dt * q * (back @ cp.clip(p["c7"] * u + p["c8"] * v + p["c9"], 0, p["maxH"]))) / damping
        a = dt * q * growth * diffusion / damping
        new_w = sn.batched_cg(cp, mass, stiffness, a, right, 2 * w - previous, mass_diagonal + a * stiffness_diagonal, 1e-6)
        u, v, previous, w = new_u, new_v, w, new_w
    total = np.maximum(np.bincount(owner, weights=volume, minlength=lizard.n), 1e-9)
    mean = lambda field: np.array([np.bincount(owner, weights=volume * column, minlength=lizard.n) / total for column in cp.asnumpy(field).T])
    return np.stack([mean(u), mean(v), (network.to_scales @ cp.asnumpy(w)).T], axis=1)


if __name__ == "__main__":
    lizard = rl.Lizard()
    lizard.parameters["initTime"], lizard.parameters["finalTime"] = 225.0, 1693.0
    start = rr.start_states(lizard, lizard.parameters)
    backup = Path("runs/real_lizard/grid_169")
    if not backup.exists():
        backup.mkdir()
        for name in ("one_value", "relief", "no_relief"):
            shutil.copy2(f"runs/real_lizard/{name}.npz", backup)
    rows = [(ZERO, long) for long in rr.FACTORS]
    for name in ("one_value", "relief", "no_relief"):
        begin, base = time.time(), dict(np.load(backup / f"{name}.npz"))
        assert len(base["settings"]) == 169
        states = rr.one_value(lizard, rows, start) if name == "one_value" else without_short_range(lizard, start, name == "no_relief", rr.FACTORS)
        np.savez(f"runs/real_lizard/{name}.npz", settings=np.concatenate([base["settings"], rows]), states=np.concatenate([base["states"], states]))
        print(name, f"without short-range exchange: {time.time() - begin:.0f} s", flush=True)
    fine, p = {}, drd.read_control_file("runs/A_authors_example/controlFile.txt")
    for name, (short, long) in FINE.items():
        begin = time.time()
        network = build(lizard, name == "no_relief", 21, 6.0)[0]
        fine[name] = network.simulate_batch(start, p, rr.SIGMA * np.array([[short, short, long]]))[0]
        fine[f"{name}_setting"] = (short, long)
        print(name, f"fine check with {network.n} nodes: {time.time() - begin:.0f} s", flush=True)
    np.savez("runs/real_lizard/fine_check.npz", **fine)
