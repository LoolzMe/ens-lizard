"""
Reference 3D reaction-diffusion pipeline around the authors' GPU solver RD-Curvilinear
(Jahanbakhsh & Milinkovitch, Current Biology 2022; https://github.com/LANEvol/RD-Curvilinear).

The solver itself is a closed-source binary. This module does everything around it:
  * read / write the structured-grid VTK files the binary uses,
  * compute the curvilinear metric exactly as the binary expects it,
  * build heterogeneous skin domains (Current Biology 2022, Fig. 5B) on top of the authors'
    homogeneous reference domain,
  * write control files and run the binary,
  * reduce 3D results to one colour per scale and compare runs (scale-by-scale error),
  * the benchmark plots (top views with wrong scales circled, u/v profiles, error histograms).

Conventions (all reverse-engineered from the authors' example and checked to float precision):
  * grid arrays are stored as [k, j, i] = [z-layer, y-row, x-column]; VTK order is x fastest.
  * Metric_1..9 = d xi_b / d x_a written row by row (a = Cartesian x, y, z; b = grid index i, j, k),
    from a least-squares fit over the 3x3x3 stencil, offsets taken from the centre node, no intercept.
"""
import glob
import os
import re
import subprocess

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree

# ---------------------------------------------------------------------------------------------
# Geometry constants of the authors' homogeneous reference domain (example/grid_input.vtk),
# obtained by fitting the Current Biology Fig. 5B formula to that file.
# ---------------------------------------------------------------------------------------------
LATTICE_X0 = 101.26107           # x of the first bump centre in the bottom row (grid units)
LATTICE_Y0 = 57.58059            # y of the bottom row of bump centres
SCALE_SPACING = 206.24772        # S: centre-to-centre distance between neighbouring scales
GAUSSIAN_WIDTH = 0.28 * SCALE_SPACING   # sigma = 0.28 S   (paper value for the ocellated lizard)
GAUSSIAN_EXPONENT = 1.0                 # p = 1            (paper value for the ocellated lizard)
MEAN_CENTRE_HEIGHT = 119.837616  # mean h_c: top-surface height at scale centres
MEAN_EDGE_HEIGHT = 40.0          # mean h_e: top-surface height at scale edges
# bottom of the chromatophore domain as a function of the top surface: z_bottom = polyval(coeffs, z_top)
BOTTOM_FROM_TOP_POLYNOMIAL = [1.47016709e-03, 3.29480354e-01, 7.95131706e+00]
# sigma_c and sigma_e are not published. These values reproduce the digitised "Gaussian bumps" histogram of
# Current Biology 2022 Fig. 5C (good fits for sigma_c 14-17, sigma_e 11-13; the histogram does not pin them down
# sharply). Replace them if the authors send theirs.
ESTIMATED_SIGMA_CENTRE = 15.0
ESTIMATED_SIGMA_EDGE = 12.0


# =============================================================================================
# 1. VTK input / output
# =============================================================================================
def read_vtk_structured_grid(path):
    """Read an ASCII VTK STRUCTURED_GRID file (the format used by RD-Curvilinear).

    Returns a dict with
        'dimensions': (nx, ny, nz)
        'points':     array (nz, ny, nx, 3) of node coordinates
        'fields':     dict name -> array (nz, ny, nx), in file order
    """
    with open(path) as file:
        tokens = file.read().split()
    position = tokens.index("DIMENSIONS")
    nx, ny, nz = (int(tokens[position + 1]), int(tokens[position + 2]), int(tokens[position + 3]))
    n_points = nx * ny * nz
    position = tokens.index("POINTS")
    start = position + 3
    points = np.array(tokens[start:start + 3 * n_points], dtype=float).reshape(nz, ny, nx, 3)
    position = start + 3 * n_points
    fields = {}
    while position < len(tokens):
        if tokens[position] == "SCALARS":
            name = tokens[position + 1]
            position += 3                                   # SCALARS name type
            if tokens[position] != "LOOKUP_TABLE":          # optional number of components
                position += 1
            position += 2                                   # LOOKUP_TABLE default
            fields[name] = np.array(tokens[position:position + n_points], dtype=float).reshape(nz, ny, nx)
            position += n_points
        else:
            position += 1
    return {"dimensions": (nx, ny, nz), "points": points, "fields": fields}


def _format_values(values):
    return " ".join(f"{value:.6f}" for value in np.asarray(values, dtype=float).ravel())


def write_vtk_structured_grid(path, points, fields):
    """Write points (nz, ny, nx, 3) and scalar fields {name: (nz, ny, nx)} in the authors' input format."""
    nz, ny, nx, _ = points.shape
    n_points = nx * ny * nz
    with open(path, "w") as file:
        file.write("# vtk DataFile Version 2.0\nVTK from Matlab\nASCII\nDATASET STRUCTURED_GRID\n")
        file.write(f"DIMENSIONS {nx} {ny} {nz}\nPOINTS {n_points} float\n")
        file.write(_format_values(points.reshape(-1, 3)) + "\n")
        file.write(f"POINT_DATA {n_points}\n")
        for name, values in fields.items():
            file.write(f"SCALARS {name} float\nLOOKUP_TABLE default\n")
            file.write(_format_values(values) + "\n")


# =============================================================================================
# 2. Curvilinear metric (what the binary needs as Metric_1..9)
# =============================================================================================
def compute_metric(points):
    """Least-squares metric d xi_b / d x_a at every node, shape (nz, ny, nx, 3, 3).

    For each node, fit  (xi_neighbour - xi_node) = A (x_neighbour - x_node)  over the existing nodes
    of its 3x3x3 stencil (xi = grid indices i, j, k). Matches the authors' Metric fields to ~3e-6.
    """
    nz, ny, nx, _ = points.shape
    k_index, j_index, i_index = np.meshgrid(np.arange(nz), np.arange(ny), np.arange(nx), indexing="ij")
    sum_dx_dx = np.zeros((nz, ny, nx, 3, 3))
    sum_dx_dxi = np.zeros((nz, ny, nx, 3, 3))
    for dk in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for di in (-1, 0, 1):
                kk, jj, ii = k_index + dk, j_index + dj, i_index + di
                exists = ((kk >= 0) & (kk < nz) & (jj >= 0) & (jj < ny) & (ii >= 0) & (ii < nx)).astype(float)
                neighbour = points[np.clip(kk, 0, nz - 1), np.clip(jj, 0, ny - 1), np.clip(ii, 0, nx - 1)]
                dx = (neighbour - points) * exists[..., None]
                dxi = np.array([di, dj, dk], dtype=float) * exists[..., None]
                sum_dx_dx += dx[..., :, None] * dx[..., None, :]
                sum_dx_dxi += dx[..., :, None] * dxi[..., None, :]
    return np.linalg.solve(sum_dx_dx, sum_dx_dxi)


def metric_to_fields(metric):
    """Metric array (..., 3, 3) -> {'Metric_1': ..., 'Metric_9': ...} in the binary's ordering."""
    return {f"Metric_{3 * a + b + 1}": metric[..., a, b] for a in range(3) for b in range(3)}


# =============================================================================================
# 3. Skin geometry (Current Biology 2022, Fig. 5B)
# =============================================================================================
def lattice_centres(x0=LATTICE_X0, y0=LATTICE_Y0, spacing=SCALE_SPACING, rows=range(-1, 9), columns=range(-1, 10)):
    """Hexagonal lattice of bump centres (odd rows shifted left by half a spacing, as in the example).
    Includes one extra ring around the domain so that bumps cut by the border are represented."""
    return np.array([[x0 + i * spacing - (j % 2) * spacing / 2, y0 + j * spacing * np.sqrt(3) / 2]
                     for j in rows for i in columns])


def normalised_bump_profile(r, spacing=SCALE_SPACING, width=GAUSSIAN_WIDTH, exponent=GAUSSIAN_EXPONENT):
    """max((f(r) - f(S/2)) / (1 - f(S/2)), 0) with f(r) = exp(-(r^2 / (2 sigma^2))^p): 1 at the centre, 0 at the edge."""
    f = lambda radius: np.exp(-(radius ** 2 / (2 * width ** 2)) ** exponent)
    return np.maximum((f(r) - f(spacing / 2)) / (1 - f(spacing / 2)), 0.0)


def neighbour_pairs(centres, spacing=SCALE_SPACING):
    """All pairs (i, j), i < j, of neighbouring bump centres."""
    return sorted(cKDTree(centres).query_pairs(1.1 * spacing))


def top_height_for_thickness(thickness):
    """Top-surface height at which the chromatophore domain (top - bottom) has the given thickness."""
    a, b, c = BOTTOM_FROM_TOP_POLYNOMIAL           # thickness = top - (a top^2 + b top + c)
    roots = np.roots([-a, 1 - b, -c - thickness])
    return float(np.min(roots[roots > 0]))


def sample_heights(centres, sigma_centre, sigma_edge, seed, mean_centre=MEAN_CENTRE_HEIGHT,
                   mean_edge=MEAN_EDGE_HEIGHT, minimum_thickness=4.0):
    """h_c ~ N(mean_c, sigma_c) for each bump, h_e ~ N(mean_e, sigma_e) for each edge (pair of neighbours).
    Edge heights that would leave less than minimum_thickness of chromatophore domain are redrawn
    (truncated normal) -- our assumption; the paper does not say how very thin borders were handled."""
    rng = np.random.default_rng(seed)
    centre_heights = mean_centre + sigma_centre * rng.standard_normal(len(centres))
    lowest_edge = top_height_for_thickness(minimum_thickness)
    edge_heights = {}
    for pair in neighbour_pairs(centres):
        height = mean_edge + sigma_edge * rng.standard_normal()
        while height < lowest_edge:
            height = mean_edge + sigma_edge * rng.standard_normal()
        edge_heights[pair] = height
    return centre_heights, edge_heights


def top_surface_formula(x, y, centres, centre_heights, edge_heights, edge_blur_cells=4.0):
    """Top-surface height h(x, y) = h_e + (h_c - h_e) * profile(r), with h_c of the nearest bump and h_e of
    the nearest edge. The per-edge heights are blurred over a few grid cells so that the surface has no
    steps or creases where two different edges meet (the paper does not say how this was handled)."""
    tree = cKDTree(centres)
    xy = np.column_stack([x.ravel(), y.ravel()])
    distances, nearest = tree.query(xy, k=7)
    own = centres[nearest[:, 0]]
    best_bisector = np.full(len(xy), np.inf)
    edge_height = np.full(len(xy), MEAN_EDGE_HEIGHT)
    for column in range(1, 7):
        other = nearest[:, column]
        separation = np.linalg.norm(centres[other] - own, axis=1)
        bisector_distance = (distances[:, column] ** 2 - distances[:, 0] ** 2) / (2 * separation)
        height_here = np.array([edge_heights.get(tuple(sorted((a, b))), np.nan)
                                for a, b in zip(nearest[:, 0], other)])
        better = (bisector_distance < best_bisector) & ~np.isnan(height_here)
        best_bisector[better] = bisector_distance[better]
        edge_height[better] = height_here[better]
    edge_height = edge_height.reshape(x.shape)
    if edge_blur_cells > 0:
        edge_height = gaussian_filter(edge_height, edge_blur_cells, mode="nearest")
    profile = normalised_bump_profile(distances[:, 0]).reshape(x.shape)
    centre_height = centre_heights[nearest[:, 0]].reshape(x.shape)
    return edge_height + (centre_height - edge_height) * profile


def heterogeneous_points(reference_points, sigma_centre, sigma_edge, seed):
    """New grid = authors' reference grid with its top surface perturbed by
    [formula with sampled h_c, h_e] - [formula with mean h_c, h_e].
    With sigma_centre = sigma_edge = 0 this returns the reference grid unchanged (bit for bit)."""
    nz = reference_points.shape[0]
    x, y = reference_points[0, ..., 0], reference_points[0, ..., 1]
    reference_top = reference_points[-1, ..., 2]
    centres = lattice_centres()
    centre_heights, edge_heights = sample_heights(centres, sigma_centre, sigma_edge, seed)
    mean_centres = np.full(len(centres), MEAN_CENTRE_HEIGHT)
    mean_edges = {pair: MEAN_EDGE_HEIGHT for pair in edge_heights}
    perturbation = (top_surface_formula(x, y, centres, centre_heights, edge_heights)
                    - top_surface_formula(x, y, centres, mean_centres, mean_edges))
    if sigma_centre == 0 and sigma_edge == 0:
        perturbation[:] = 0.0
    # change the reference coordinates by the perturbation (keeps sigma = 0 bit-identical to the reference)
    reference_bottom = reference_points[0, ..., 2]
    top = reference_top + perturbation
    bottom = reference_bottom + (np.polyval(BOTTOM_FROM_TOP_POLYNOMIAL, top)
                                 - np.polyval(BOTTOM_FROM_TOP_POLYNOMIAL, reference_top))
    if np.any(top - bottom <= 1.0):
        raise ValueError("sampled geometry has (near-)zero thickness somewhere; reduce the sigmas")
    layer_fraction = np.linspace(0, 1, nz)[:, None, None]
    points = reference_points.copy()
    if np.any(perturbation != 0):
        points[..., 2] = bottom[None] + layer_fraction * (top - bottom)[None]
    return points, centre_heights, edge_heights


def write_input_grid(path, points, initial_fields):
    """Write a complete solver input: geometry, initial u, v, w and the metric computed from the geometry."""
    fields = {name: initial_fields[name] for name in ("u", "v", "w")}
    fields.update(metric_to_fields(compute_metric(points)))
    write_vtk_structured_grid(path, points, fields)


# =============================================================================================
# 4. Control file and running the binary
# =============================================================================================
def write_control_file(template_path, output_path, input_grid_name, output_name, overrides=None):
    """Copy the authors' control file, changing the input grid, output name and any other keyword."""
    changes = {"inputGrid": input_grid_name, "outputName": output_name, **(overrides or {})}
    lines = []
    with open(template_path) as file:
        for line in file:
            parts = line.split()
            if parts and parts[0] in changes:
                line = f"{parts[0]} {changes.pop(parts[0])}\n"
            lines.append(line)
    for key, value in changes.items():          # keywords not present in the template
        lines.append(f"{key} {value}\n")
    with open(output_path, "w") as file:
        file.writelines(lines)


def run_solver(binary_path, run_directory, control_file_name="controlFile.txt", library_path="", log_name="solver.log"):
    """Run RD-Curvilinear in run_directory (blocking). Output VTK files are written there."""
    environment = os.environ.copy()
    if library_path:
        environment["LD_LIBRARY_PATH"] = library_path + ":" + environment.get("LD_LIBRARY_PATH", "")
    with open(os.path.join(run_directory, log_name), "w") as log:
        completed = subprocess.run([os.path.abspath(binary_path), control_file_name], cwd=run_directory,
                                   env=environment, stdout=log, stderr=subprocess.STDOUT)
    if completed.returncode != 0:
        raise RuntimeError(f"solver failed (exit code {completed.returncode}); see {os.path.join(run_directory, log_name)}")
    return completed.returncode


def list_outputs(run_directory, output_name="output"):
    """Output VTK files of a run, sorted by the number in their name (iteration)."""
    files = glob.glob(os.path.join(run_directory, f"{output_name}*.vtk"))
    number = lambda path: int(re.findall(r"(\d+)", os.path.basename(path))[-1]) if re.findall(r"\d+", os.path.basename(path)) else -1
    return sorted(files, key=number)


# =============================================================================================
# 5. From 3D fields to one colour per scale, and comparisons between runs
# =============================================================================================
def scales_inside_domain(points, centres=None, tolerance=10.0):
    """Centres of the bumps lying inside the domain (the 64 scales of the benchmark)."""
    centres = lattice_centres() if centres is None else centres
    x, y = points[0, ..., 0], points[0, ..., 1]
    inside = ((centres[:, 0] >= x.min() - tolerance) & (centres[:, 0] <= x.max() + tolerance)
              & (centres[:, 1] >= y.min() - tolerance) & (centres[:, 1] <= y.max() + tolerance))
    return centres[inside]


def scale_core_labels(points, centres, core_area_fraction=0.3, spacing=SCALE_SPACING):
    """Label map (ny, nx): index of the scale whose central region contains the column, -1 elsewhere.
    The central region is a disc covering core_area_fraction of the hexagonal scale area
    (Zakany & Milinkovitch PRX 2023 average over the central 30% of each scale)."""
    core_radius = spacing * np.sqrt(core_area_fraction * (np.sqrt(3) / 2) / np.pi)
    x, y = points[0, ..., 0], points[0, ..., 1]
    distance, nearest = cKDTree(centres).query(np.column_stack([x.ravel(), y.ravel()]))
    labels = np.where(distance < core_radius, nearest, -1)
    return labels.reshape(x.shape)


def scale_states(points, fields, labels, n_scales):
    """Volume-weighted mean (u, v, w) over the central region of each scale, shape (n_scales, 3).
    Nodes are equally spaced across the thickness, so each column is weighted by its thickness."""
    thickness = points[-1, ..., 2] - points[0, ..., 2]
    states = np.zeros((n_scales, 3))
    for component, name in enumerate(("u", "v", "w")):
        column_mean = fields[name].mean(axis=0)                  # average over the z layers
        weighted_sum = np.bincount(labels[labels >= 0], weights=(column_mean * thickness)[labels >= 0], minlength=n_scales)
        weight = np.bincount(labels[labels >= 0], weights=thickness[labels >= 0], minlength=n_scales)
        states[:, component] = weighted_sum / weight
    return states


def is_green(states):
    """Green (xanthophore-rich) scales have high v and low u; black scales the opposite."""
    return states[:, 1] > states[:, 0]


def scale_by_scale_error(states, reference_states):
    """E_sbs (Current Biology 2022): mean distance between scale states, normalised by the distance between
    the mean green and mean black states of the reference. Also returns the fraction of scales whose
    colour (green/black) differs."""
    green = is_green(reference_states)
    colour_distance = np.linalg.norm(reference_states[green].mean(0) - reference_states[~green].mean(0))
    continuous_error = np.mean(np.linalg.norm(states - reference_states, axis=1)) / colour_distance
    colour_mismatch = np.mean(is_green(states) != green)
    return continuous_error, colour_mismatch


# =============================================================================================
# 6. Figures in the style of Fofonjka & Milinkovitch, Nat. Commun. 2021 (paper 2), Figs. 2-4
# =============================================================================================
PAPER_GREEN = (0.20, 0.93, 0.20)        # bright pattern green
LINE_GREEN = (0.13, 0.60, 0.13)         # v in profiles
LINE_ORANGE = (1.00, 0.60, 0.00)        # w in profiles
PAPER_RED = (1.00, 0.18, 0.00)          # profile line, arrows
BORDER_RED = (1.00, 0.55, 0.55)         # scale borders in profiles
LABEL_GREY = "#e3e3e3"                  # background of label boxes


def apply_paper_style():
    """Matplotlib settings close to the paper: light sans-serif text, thin black frames, small ticks."""
    import matplotlib as mpl
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"],
        "font.size": 10, "axes.titlesize": 10, "axes.labelsize": 10, "legend.fontsize": 9,
        "axes.linewidth": 0.8, "axes.edgecolor": "black",
        "xtick.major.width": 0.8, "ytick.major.width": 0.8, "xtick.major.size": 3, "ytick.major.size": 3,
        "lines.linewidth": 1.2, "legend.frameon": True, "legend.fancybox": False, "legend.edgecolor": "0.6",
        "legend.framealpha": 1.0, "legend.handlelength": 1.2, "savefig.dpi": 200, "figure.dpi": 110,
    })


def panel_letter(axis, letter, on_image=False):
    """Panel letter: inside the top-left corner on a grey box for images (as in Fig. 4B),
    just outside the top-left corner for data plots so it never hides data."""
    if on_image:
        axis.text(0.012, 0.985, letter, transform=axis.transAxes, ha="left", va="top", fontsize=17, color="0.15",
                  bbox=dict(boxstyle="square,pad=0.15", facecolor=LABEL_GREY, edgecolor="none"), zorder=10)
    else:
        axis.text(-0.02, 1.02, letter, transform=axis.transAxes, ha="right", va="bottom", fontsize=17, color="0.15")


def label_box(axis, text):
    """Model or view name in a grey box in the top-right corner (e.g. 'Fick-Jacobs', '3D')."""
    axis.text(0.985, 0.975, text, transform=axis.transAxes, ha="right", va="top", fontsize=10, color="black",
              bbox=dict(boxstyle="square,pad=0.25", facecolor=LABEL_GREY, edgecolor="none"), zorder=10)


def boxed(axis):
    """Thin black frame without ticks (image panels)."""
    axis.set_xticks([]); axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(True); spine.set_linewidth(0.8); spine.set_color("black")


def cell_states(points, fields, core_area_fraction=0.3):
    """Mean (u, v, w) of every scale cell (all lattice bumps, including those cut by the border), and the map
    (ny, nx) of which cell each column belongs to. The mean is taken over the central region of the scale
    (as in scale_states); for border bumps with no central nodes inside the domain, over the whole cell."""
    centres = lattice_centres()
    x, y = points[0, ..., 0], points[0, ..., 1]
    distance, cell = cKDTree(centres).query(np.column_stack([x.ravel(), y.ravel()]))
    core_radius = SCALE_SPACING * np.sqrt(core_area_fraction * (np.sqrt(3) / 2) / np.pi)
    thickness = (points[-1, ..., 2] - points[0, ..., 2]).ravel()
    in_core = distance < core_radius
    has_core = np.bincount(cell[in_core], minlength=len(centres)) > 0
    use = np.where(has_core[cell], in_core, True)            # core nodes, or the whole cell if it has none
    states = np.zeros((len(centres), 3))
    for component, name in enumerate(("u", "v", "w")):
        column_mean = fields[name].mean(axis=0).ravel()
        weighted = np.bincount(cell[use], weights=(column_mean * thickness)[use], minlength=len(centres))
        weight = np.bincount(cell[use], weights=thickness[use], minlength=len(centres))
        states[:, component] = weighted / np.maximum(weight, 1e-12)
    return states, cell.reshape(x.shape)


def pattern_image(points, fields, binary=True, v_low=None, v_high=None):
    """RGB image in which every scale is one uniform cell: green or black (binary=True, green when v > u),
    or a uniform green intensity proportional to the cell's mean v (binary=False, e.g. for initial conditions)."""
    states, cell = cell_states(points, fields)
    if binary:
        intensity = is_green(states).astype(float)
    else:
        v = states[:, 1]
        low = v.min() if v_low is None else v_low
        high = v.max() if v_high is None else v_high
        intensity = np.clip((v - low) / (high - low + 1e-12), 0, 1)
    return intensity[cell][..., None] * np.array(PAPER_GREEN)


def plot_pattern(axis, points, fields, label=None, letter=None, binary=True, wrong_scale_centres=None,
                 circle_radius=0.22 * SCALE_SPACING, profile_y=None, v_low=None, v_high=None):
    """Top view in the paper's style: one uniform colour per scale, label box, panel letter, white circles on
    scales whose colour is wrong, red dotted line where the profile is taken."""
    from matplotlib.patches import Circle
    x, y = points[0, ..., 0], points[0, ..., 1]
    axis.imshow(pattern_image(points, fields, binary, v_low, v_high), origin="lower",
                extent=[x.min(), x.max(), y.min(), y.max()], interpolation="nearest")
    for centre in ([] if wrong_scale_centres is None else wrong_scale_centres):
        axis.add_patch(Circle(centre, circle_radius, fill=False, edgecolor="white", linewidth=1.6))
    if profile_y is not None:
        axis.axhline(profile_y, color=PAPER_RED, linestyle=(0, (2, 2)), linewidth=2)
    axis.set_xlim(x.min(), x.max()); axis.set_ylim(y.min(), y.max())
    boxed(axis)
    if label: label_box(axis, label)
    if letter: panel_letter(axis, letter, on_image=True)


def scale_borders_along_row(points, row, centres=None):
    """x positions where the grid row crosses a scale border (change of nearest scale centre)."""
    centres = lattice_centres() if centres is None else centres
    xy = points[0, row, :, :2]
    nearest = cKDTree(centres).query(xy)[1]
    change = np.nonzero(np.diff(nearest))[0]
    return 0.5 * (xy[change, 0] + xy[change + 1, 0])


def plot_profiles(axis, points, fields, profile_y, components=("u", "v"), show_borders=True, letter=None):
    """Concentrations along the row closest to profile_y: plain line = average across the depth (z),
    shade = minimum-maximum interval in z (Fig. 2F / 4C of the paper)."""
    row = int(np.argmin(np.abs(points[0, :, 0, 1] - profile_y)))
    x = points[0, row, :, 0]
    if show_borders:
        for border in scale_borders_along_row(points, row):
            axis.axvline(border, color=BORDER_RED, linewidth=0.7, zorder=0)
    styles = {"u": ("black", "0.55"), "v": (LINE_GREEN, (0.55, 0.85, 0.55)), "w": (LINE_ORANGE, (1.0, 0.82, 0.5))}
    for name in components:
        line_colour, band_colour = styles[name]
        values = fields[name][:, row, :]
        axis.fill_between(x, values.min(0), values.max(0), color=band_colour, alpha=0.6, linewidth=0)
        axis.plot(x, values.mean(0), color=line_colour, label=name)
    axis.set_xlim(x.min(), x.max()); axis.set_ylim(bottom=0)
    axis.set_ylabel("Concentration")
    axis.legend(loc="upper right")
    if letter: panel_letter(axis, letter)


def plot_depth_section(axis, points, fields, profile_y, layer_height=4):
    """Strip under a profile: v along the profile row through all z layers, green on black (Fig. 2C/F, bottom)."""
    row = int(np.argmin(np.abs(points[0, :, 0, 1] - profile_y)))
    v = np.clip((fields["v"][:, row, :] - 1.0) / 5.0, 0, 1)
    strip = np.repeat(v, layer_height, axis=0)[..., None] * np.array(PAPER_GREEN)
    x = points[0, row, :, 0]
    axis.imshow(strip, origin="lower", aspect="auto", extent=[x.min(), x.max(), 0, 1], interpolation="nearest")
    axis.set_yticks([]); axis.set_ylabel("z", rotation=0, labelpad=8, va="center")
    axis.set_xlabel("x (grid units)")


def plot_height_map(axis, points, label="2D height map", letter=None, add_colorbar=True):
    """Top-surface height as a black-to-red map (Fig. 4A, right panel)."""
    from matplotlib.colors import LinearSegmentedColormap
    black_red = LinearSegmentedColormap.from_list("black_red", [(0, 0, 0), (0.55, 0.0, 0.0), (1.0, 0.1, 0.05)])
    x, y = points[0, ..., 0], points[0, ..., 1]
    image = axis.imshow(points[-1, ..., 2], origin="lower", extent=[x.min(), x.max(), y.min(), y.max()], cmap=black_red)
    boxed(axis)
    if label:
        axis.text(0.03, 0.04, label, transform=axis.transAxes, color="white", fontsize=11, ha="left", va="bottom")
    if letter: panel_letter(axis, letter, on_image=True)
    if add_colorbar:                       # small bar inside the image, as in Fig. 4A
        import matplotlib.pyplot as plt
        bar_axis = axis.inset_axes([0.91, 0.12, 0.035, 0.72])
        bar = plt.colorbar(image, cax=bar_axis)
        bar.outline.set_edgecolor("white"); bar.outline.set_linewidth(0.6)
        bar.ax.tick_params(colors="white", labelsize=8, length=2)
    return image


def plot_cross_section(axis, points, profile_y, letter=None):
    """Vertical section of the chromatophore domain along the profile row, with the node layers."""
    row = int(np.argmin(np.abs(points[0, :, 0, 1] - profile_y)))
    x = points[0, row, :, 0]
    axis.fill_between(x, points[0, row, :, 2], points[-1, row, :, 2], color="0.25")
    for k in range(points.shape[0]):
        axis.plot(x, points[k, row, :, 2], color="0.7", linewidth=0.5)
    for border in scale_borders_along_row(points, row):
        axis.axvline(border, color=BORDER_RED, linewidth=0.7, zorder=0)
    axis.set_xlim(x.min(), x.max()); axis.set_xlabel("x (grid units)"); axis.set_ylabel("z")
    label_box(axis, "section")
    if letter: panel_letter(axis, letter)


def plot_error_histogram(axis, errors, xlabel="E_sbs", letter=None, bins=12):
    """Histogram over heterogeneous domains: green bars, black edges, red dashed mean."""
    errors = np.asarray(errors)
    axis.hist(errors, bins=bins, color=PAPER_GREEN, edgecolor="black", linewidth=0.6)
    axis.axvline(errors.mean(), color=PAPER_RED, linestyle=(0, (3, 2)), linewidth=1.6,
                 label=f"mean = {100 * errors.mean():.1f}%")
    from matplotlib.ticker import PercentFormatter
    axis.xaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
    axis.set_xlabel(xlabel); axis.set_ylabel("Counts"); axis.legend(loc="upper right")
    if letter: panel_letter(axis, letter)
