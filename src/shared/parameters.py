import numpy as np
import matplotlib.colors as mcolors

# Continuous 3D Reaction-Diffusion parameters (Manukyan et al., Nature 2017)
RD_PARAMS = {
    "c1": -0.04,
    "c2": -0.056,
    "c3": 0.382,
    "c4": -0.05,
    "c5": 0.0,
    "c6": 0.25,
    "c7": 0.016,
    "c8": -0.03,
    "c9": 0.24,
    "cu": 0.02,
    "cv": 0.025,
    "cw": 0.06,
    "Fmax": 0.5,
    "Du": 1.125,
    "Dv": 1.125,
    "Dw": 13.5,
    "u0": 3.305,
    "v0": 3.390,
    "w0": 3.188,
}

# Initial concentration states for hexagonal prisms in Fig. 2A-F
PRISM_INIT = {
    "green": (1.2, 6.6, 2.3),
    "black": (5.3, 0.92, 4.0),
}

# Discrete Reaction-Diffusion (dRD) renormalized parameters (Smirnov derivation, Page 10)
DRD_PARAMS = {
    "Du_d": 0.00033,
    "Dv_d": 0.00033,
    "Dw_d": 0.00396,
    "dt_d": 1.0,
    "D_min": 0.039,
    "d_scale": 20.0,
    "black_init": (6.85, 0.09, 4.75),
    "green_init": (0.05, 5.35, 0.09),
}

# Canonical 1-ring probabilistic Cellular Automaton flip probabilities (Fig. 6a)
CA_RULES = {
    "pG": np.array([0.0, 0.0, 0.01, 0.12, 0.42, 0.82, 1.00], dtype=np.float32),
    "pB": np.array([0.0, 0.0, 0.00, 0.01, 0.10, 0.45, 0.95], dtype=np.float32),
}


def get_lizard_cmap():
    cmap = mcolors.LinearSegmentedColormap.from_list("lizard_skin", ["black", "#00ff22"])
    cmap.set_bad(color="#ff0055")
    return cmap
