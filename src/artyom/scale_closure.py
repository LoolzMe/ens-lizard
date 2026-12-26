"""
What a one-value-per-scale model assumes, and tests of every assumption (notebook 04).

Exact balance of scale i (volume V_i, volume average U_i), obtained by summing the discrete equations of the
reference solver over the nodes of the scale. Nothing is approximated:

    V_i [(1 + dt q c_k) U_i^new - U_i^old] = dt q V_i <P_k(c)>_i  +  dt q s(t) d_k sum_j F_ij,k^new

    <P(c)>_i  volume average of the production terms,      F_ij = exact diffusive exchange through border (i, j).

A one-value-per-scale model replaces both by functions of the averages:
    reaction closure   <P(c)>_i = P(U_i)
    flux closure       F_ij = G_ij (U_j - U_i)
Everything in this module measures these two replacements, or swaps them for the exact terms ("oracle" runs).

Units: grid units for lengths, d_k = sigma D_k / l^2. Arrays are (species, scales) or (species, pairs).
"""
import numpy as np
import scipy.sparse as sparse

import drd_models as drd
import fast_rd

COMPONENTS = drd.COMPONENTS


# =============================================================================================
# Reference run with exact budgets (GPU)
# =============================================================================================
def aggregation(cells, mass, n_cells):
    """(n_cells, nodes) matrix of volume averages and the cell volumes."""
    volumes = np.bincount(cells, weights=mass, minlength=n_cells)
    return sparse.csr_matrix((mass / volumes[cells], (cells, np.arange(len(cells)))), shape=(n_cells, len(cells))), volumes


def border_flux_operator(stiffness, cells, minimum_entries=20):
    """Matrix B with (B c)[p] = diffusive gain of scale i from scale j (i < j) for every touching pair p.
    Pairs that only touch at a corner (fewer than minimum_entries couplings) are kept too: the sum must be exact."""
    k = sparse.triu(stiffness, k=1).tocoo()
    crossing = cells[k.row] != cells[k.col]
    a, b, weight = k.row[crossing], k.col[crossing], -k.data[crossing]
    swap = cells[a] > cells[b]
    a, b = np.where(swap, b, a), np.where(swap, a, b)                       # now cell(a) < cell(b)
    codes = cells[a].astype(np.int64) * (cells.max() + 1) + cells[b]
    unique, pair = np.unique(codes, return_inverse=True)
    pairs = np.stack([unique // (cells.max() + 1), unique % (cells.max() + 1)], axis=1)
    rows = np.concatenate([pair, pair])
    matrix = sparse.csr_matrix((np.concatenate([weight, -weight]), (rows, np.concatenate([b, a]))), shape=(len(pairs), stiffness.shape[0]))
    return matrix, pairs


def reference_run(solver, stiffness, mass, cells, core_matrix, initial, p, sigma=fast_rd.SIGMA_FLAT, n_cells=64):
    """Reference simulation that records the exact budget of every scale at every step.
    Returns a dict of float32/float64 arrays, time first."""
    import cupy as cp
    import cupyx.scipy.sparse as gpu_sparse
    average, volumes = aggregation(cells, mass, n_cells)
    flux, pairs = border_flux_operator(stiffness, cells)
    gpu_average, gpu_flux, gpu_core = (gpu_sparse.csr_matrix(m) for m in (average, flux, sparse.csr_matrix(core_matrix)))
    record = {name: [] for name in ("U", "production", "flux", "variance", "core", "clipped")}

    def keep(name, value):
        record[name].append(cp.asnumpy(value).astype(np.float64 if name in ("U", "production", "flux") else np.float32))

    def state(c):
        keep("U", (gpu_average @ c).T)
        keep("core", (gpu_core @ c).T)
        keep("variance", (gpu_average @ (c * c)).T - (gpu_average @ c).T ** 2)

    def hook(step, time, old, produced, new):
        if step == 0:
            state(old[:, :, 0])
        keep("production", (gpu_average @ produced[:, :, 0]).T)
        clipped = ((produced[:, :, 0] <= 0) | (produced[:, :, 0] >= cp.asarray([p["maxF"], p["maxG"], p["maxH"]])[None])).astype(cp.float64)
        keep("clipped", (gpu_average @ clipped).T)
        keep("flux", (gpu_flux @ new[:, :, 0]).T)
        state(new[:, :, 0])
    final = fast_rd.simulate(solver, initial, p, sigma, hook=hook, tolerance=1e-8)
    result = {name: np.array(values) for name, values in record.items()}
    result.update(pairs=pairs, volumes=volumes, final=cp.asnumpy(final[:, :, 0]).astype(np.float32))
    return result


# =============================================================================================
# One-value-per-scale models, with optional exact terms
# =============================================================================================
class ScaleModel:
    """Integrates the per-scale balance with the reference solver's time splitting."""

    def __init__(self, p, volumes, pairs, sigma=fast_rd.SIGMA_FLAT, dt=1.0):
        self.p, self.volumes, self.pairs = p, volumes, pairs
        self.q = p["gdt"]
        self.n_steps, self.dt, self.start = fast_rd.time_grid(p, dt)
        self.times = self.start + self.dt * np.arange(1, self.n_steps + 1)
        self.growth = drd.coupling_growth_factor(self.times, p)
        self.decay = np.array([p["cu"], p["cv"], p["cw"]])
        self.diffusion = drd.diffusion_coefficients(p) * sigma / drd.rd_length_per_grid_unit(p) ** 2
        n, m = len(volumes), len(pairs)
        self.incidence = sparse.csr_matrix((np.concatenate([np.ones(m), -np.ones(m)]), (np.concatenate([pairs[:, 0], pairs[:, 1]]),
                                           np.tile(np.arange(m), 2))), shape=(n, m))                  # gain of each scale

    def production(self, states):
        return fast_rd.production(np, states.T[:, :, None], self.p)[:, :, 0].T

    def laplacian(self, conductances):
        """conductances: (pairs,) -> dense (n, n) graph Laplacian."""
        return (self.incidence @ sparse.diags(conductances) @ self.incidence.T).toarray()

    def run(self, initial, conductances=None, exact_flux=None, exact_production=None, anchor=None, anchor_production=False, keep=False):
        """conductances: (3, pairs) per species, or (pairs,) for all.
        exact_flux (steps, 3, pairs): use these recorded exchanges instead of (or, with anchor, in addition to) the model.
        exact_production (steps, 3, n): use the recorded averages <P(c)> instead of P(U).
        anchor (steps + 1, 3, n): recorded averages; the modelled exchange then acts only on the deviation from them,
        i.e. flux = exact + G (deviation), which is exact as long as the model follows the reference.
        anchor_production: likewise, production = exact + P(U) - P(recorded averages). Anchored terms keep the model's own
        feedback, so an error made elsewhere can still grow; a purely prescribed term would suppress it."""
        states = np.array(initial, dtype=float)
        q, dt = self.q, self.dt
        n = len(self.volumes)
        if conductances is not None:
            conductances = np.broadcast_to(conductances, (3, len(self.pairs)))
            laplacians = [self.laplacian(g) / self.volumes[:, None] for g in conductances]
            spectra = []
            for k in range(3):                                     # V^-1 L = R diag(lambda) R^-1 via the symmetric form
                root = np.sqrt(self.volumes)
                values, vectors = np.linalg.eigh(self.laplacian(conductances[k]) / np.outer(root, root))
                spectra.append((values, vectors / root[:, None], vectors.T * root[None]))
        history = [states.copy()]
        for step in range(self.n_steps):
            produced = self.production(states) if exact_production is None else exact_production[step]
            if anchor_production:
                produced = produced + self.production(states) - self.production(anchor[step])
            right = states + dt * q * produced
            strength = dt * q * self.growth[step] * self.diffusion
            if exact_flux is not None:
                right = right + strength[:, None] * (self.incidence @ exact_flux[step].T).T / self.volumes
                if anchor is not None and conductances is not None:  # implicit in the deviation
                    right = right + strength[:, None] * np.stack([laplacians[k] @ anchor[step + 1][k] for k in range(3)])
            if conductances is None:
                states = right / (1 + dt * q * self.decay)[:, None]
            else:
                new = np.empty_like(states)
                for k in range(3):
                    values, vectors, left = spectra[k]
                    new[k] = vectors @ ((left @ right[k]) / (1 + dt * q * self.decay[k] + strength[k] * values))
                states = new
            if keep:
                history.append(states.copy())
        return (states, np.array(history)) if keep else states


def best_static_conductances(budget, model):
    """Least-squares conductance of every border and species over the whole reference run: the G that minimises
    sum_t s(t)^2 |F_ij(t) - G (U_j - U_i)|^2. No static linear flux law can be closer to the exact exchange."""
    i, j = budget["pairs"].T
    difference = budget["U"][1:, :, j] - budget["U"][1:, :, i]
    weight = model.growth[:, None, None] ** 2
    return (weight * budget["flux"] * difference).sum(0) / (weight * difference ** 2).sum(0)


# =============================================================================================
# Scores
# =============================================================================================
def green(states):
    """states (3, n) or (..., 3, n): True where v > u."""
    return states[..., 1, :] > states[..., 0, :]


def wrong_colour(states, reference):
    return float(np.mean(green(states) != green(reference)))


def pattern_error(states, reference):
    """E_sbs of the paper, for (3, n) arrays of per-scale averages."""
    is_green = green(reference)
    distance = np.linalg.norm(reference[:, is_green].mean(1) - reference[:, ~is_green].mean(1))
    return float(np.mean(np.linalg.norm(states - reference, axis=0)) / distance)


# =============================================================================================
# Mechanism denial: the full model with exactly one closure of the one-value-per-scale model imposed
# =============================================================================================
class AverageExchangeModel:
    """Full thin-layer model inside every scale (resolved diffusion and reaction), but the exchange through border (i, j) is
    G_ij (U_j - U_i), computed from scale averages only. It enters at the pixels along that border, spread like the true border
    couplings. GPU. The implicit equations are solved exactly: eigen-decomposition of every isolated scale + Woodbury formula."""

    def __init__(self, stiffness, volumes, cells, pairs, n_cells=64):
        import cupy as cp
        self.cp, self.n_cells, self.pairs = cp, n_cells, pairs
        n = len(cells)
        k = stiffness.tocoo()
        same = cells[k.row] == cells[k.col]
        crossing = ~same
        order = np.argsort(cells, kind="stable")
        counts = np.bincount(cells, minlength=n_cells)
        width = counts.max()
        position = np.empty(n, dtype=int)
        position[order] = np.concatenate([np.arange(c) for c in counts])
        blocks = np.zeros((n_cells, width, width))
        off = same & (k.row != k.col)
        blocks[cells[k.row[off]], position[k.row[off]], position[k.col[off]]] = k.data[off]
        index = np.arange(width)
        blocks[:, index, index] = -blocks.sum(axis=2)                                # no flux through the borders
        root = np.ones((n_cells, width))
        root[cells, position] = 1 / np.sqrt(volumes)
        values, vectors = [], []
        for start in range(0, n_cells, 8):                                            # K_b phi = lambda M_b phi
            part = cp.asarray(blocks[start:start + 8] * root[start:start + 8, :, None] * root[start:start + 8, None, :])
            w, v = cp.linalg.eigh(part)
            values.append(cp.maximum(w, 0)); vectors.append(v * cp.asarray(root[start:start + 8])[:, :, None])
        self.values, self.vectors = cp.concatenate(values), cp.concatenate(vectors)
        self.slot = cp.asarray(cells * width + position)
        self.width, self.volumes = width, cp.asarray(volumes)
        # distribution of the exchange over border pixels and averaging rows, both in the eigenbasis
        lookup = {tuple(pair): p for p, pair in enumerate(pairs)}
        a, b, weight = k.row[crossing], k.col[crossing], np.abs(k.data[crossing])
        pair = np.array([lookup.get((min(i, j), max(i, j)), -1) for i, j in zip(cells[a], cells[b])])
        valid = pair >= 0
        a, pair, weight = a[valid], pair[valid], weight[valid]
        side = np.where(cells[a] == pairs[pair, 0], 1.0, -1.0)
        entry = np.zeros((len(pairs), n))
        np.add.at(entry, (pair, a), weight)
        totals = np.zeros((len(pairs), 2))
        np.add.at(totals, (pair, (side < 0).astype(int)), weight)
        sign = np.where(cells[None, :] == pairs[:, :1], 1.0 / totals[:, :1], -1.0 / totals[:, 1:])
        injection = entry * sign                                                      # (pairs, nodes): + into i, - into j
        scale_volume = np.bincount(cells, weights=volumes, minlength=n_cells)
        average = np.zeros((len(pairs), n))
        for p_index, (i, j) in enumerate(pairs):
            average[p_index, cells == j] = (volumes / scale_volume[j])[cells == j]
            average[p_index, cells == i] = -(volumes / scale_volume[i])[cells == i]
        self.injection = self._to_modes(cp.asarray(injection.T)).reshape(-1, len(pairs))
        self.average = self._to_modes(cp.asarray(average.T)).reshape(-1, len(pairs))

    def _to_modes(self, nodal):
        """Phi^T x for (nodes, columns) -> (cells, width, columns)."""
        padded = self.cp.zeros((self.n_cells * self.width, nodal.shape[1]))
        padded[self.slot] = nodal
        return self.cp.matmul(self.vectors.transpose(0, 2, 1), padded.reshape(self.n_cells, self.width, -1))

    def _to_nodes(self, modes):
        return self.cp.matmul(self.vectors, modes).reshape(self.n_cells * self.width, -1)[self.slot]

    def simulate(self, initial, p, conductances, sigma=fast_rd.SIGMA_FLAT, dt=1.0):
        """conductances: (variants, 3, pairs), all run at once. Returns the final fields (nodes, 3, variants)."""
        cp = self.cp
        conductances = np.asarray(conductances, float)
        variants, n_pairs = len(conductances), len(self.pairs)
        c = cp.repeat(cp.asarray(initial, dtype=float)[:, :, None], variants, axis=2)
        q, decay = p["gdt"], np.array([p["cu"], p["cv"], p["cw"]])
        diffusion = drd.diffusion_coefficients(p) * sigma / drd.rd_length_per_grid_unit(p) ** 2
        n_steps, dt, start = fast_rd.time_grid(p, dt)
        values = self.values.reshape(-1)
        g = cp.asarray(conductances)
        identity = cp.eye(n_pairs)[None]
        for step in range(n_steps):
            growth = float(drd.coupling_growth_factor(start + (step + 1) * dt, p))
            right = self.volumes[:, None, None] * (c + dt * q * fast_rd.production(cp, c, p))
            modes = self._to_modes(right.reshape(len(right), -1)).reshape(-1, 3, variants)
            for k in range(3):
                damping = 1 + dt * q * decay[k]
                a = dt * q * growth * diffusion[k] / damping
                response = 1 / (1 + a * values)
                x = modes[:, k] / damping * response[:, None]                                   # (modes, variants)
                shaped = self.injection * response[:, None]
                transfer = self.average.T @ shaped                                                # (pairs, pairs)
                inner = identity - a * g[:, k][:, :, None] * transfer[None]
                load = a * g[:, k] * (self.average.T @ x).T                                        # (variants, pairs)
                modes[:, k] = x + shaped @ cp.linalg.solve(inner, load[:, :, None])[:, :, 0].T
            c = self._to_nodes(modes.reshape(self.n_cells, self.width, -1)).reshape(-1, 3, variants)
        return cp.asnumpy(c)
