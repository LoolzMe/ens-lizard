"""
Scoring of the model comparison (PROTOCOL_03.md): reads the predictions of run_model_comparison.py and the 3D runs.

Scores per skin: E_sbs (primary), geometry response r (correlation over scales of the change of v - u relative to Run A),
flips (recall, precision, F1), and the wrong-geometry control (the same predictions scored against other skins' 3D runs).
"""
import json
from pathlib import Path

import numpy as np
from scipy import stats

import rd3d_reference as rd

RUNS = Path("runs")
OUT = RUNS / "comparison"
KINDS = ("diffusion", "pattern")                     # which calibration set the scalar
SKINS = {"dev": [RUNS / f"C_heterogeneous_seed_{seed:03d}" for seed in range(10)],
         "test": [RUNS / f"T_test_seed_{seed:03d}" for seed in range(10, 30)]}


def reference_states(split):
    """Authors' final per-scale states of every skin, (n_skins, 64, 3); cached for the test skins after opening them."""
    cache = OUT / f"authors_{split}.npy"
    if cache.exists():
        return np.load(cache)
    points = rd.read_vtk_structured_grid(RUNS / "A_authors_example" / "grid_input.vtk")["points"]
    centres = rd.scales_inside_domain(points)
    labels = rd.scale_core_labels(points, centres)
    states = []
    for directory in SKINS[split]:
        result = rd.read_vtk_structured_grid(rd.list_outputs(directory)[-1])
        states.append(rd.scale_states(result["points"], result["fields"], labels, len(centres)))
    np.save(cache, np.array(states))
    return np.array(states)


def load_predictions(split, kind):
    """{model: (Run A states (64, 3), skin states (n_skins, 64, 3))} for one calibration."""
    calibration = json.loads((OUT / "calibration.json").read_text())
    column = KINDS.index(kind)
    result = {}
    for name, numbers in calibration.items():
        if not isinstance(numbers, dict):
            continue
        key = name.split(":")[0].replace(" ", "_")
        run_a = np.load(OUT / f"run_a_{key}.npy")[int(np.argmin(np.abs(np.array(numbers["sigmas"]) - numbers[f"{kind}_scalar"])))]
        result[name] = (run_a, np.array([np.load(OUT / f"{d.name}_{key}.npz")["states"][column] for d in SKINS[split]]))
    other = np.load(OUT / f"{split}_run_a_based.npz")
    result["10: adjoint sensitivity"] = (other["adjoint_a"][column], other["adjoint"][:, column])
    result["11: Ising"] = (other["ising_a"], other["ising"])
    return result


def margin(states):
    return states[..., 1] - states[..., 0]


def score(prediction_a, predictions, reference_a, references):
    """Dictionary of per-skin scores."""
    n = len(references)
    error = np.array([rd.scale_by_scale_error(predictions[i], references[i]) for i in range(n)])
    change, change_3d = margin(predictions) - margin(prediction_a), margin(references) - margin(reference_a)
    correlation = np.array([np.corrcoef(a, b)[0, 1] if a.std() > 1e-9 else 0.0 for a, b in zip(change, change_3d)])
    # wrong geometry: prediction for skin i against the 3D runs of all other skins
    wrong_error = np.array([np.mean([rd.scale_by_scale_error(predictions[i], references[j])[0] for j in range(n) if j != i]) for i in range(n)])
    # the same average with the roles exchanged removes differences in difficulty between skins
    wrong_error = (wrong_error + np.array([np.mean([rd.scale_by_scale_error(predictions[i], references[j])[0] for i in range(n) if i != j]) for j in range(n)])) / 2
    wrong_correlation = np.array([np.mean([np.corrcoef(change[j], change_3d[i])[0, 1] if change[j].std() > 1e-9 else 0.0
                                           for j in range(n) if j != i]) for i in range(n)])
    # geometry only: the reference's own Run A pattern plus the change the model predicts for this skin
    anchored = np.array([rd.scale_by_scale_error(reference_a + predictions[i] - prediction_a, references[i])[0] for i in range(n)])
    flips, flips_3d = change_sign(predictions, prediction_a), change_sign(references, reference_a)
    hits, total, total_3d = (flips & flips_3d).sum(), flips.sum(), flips_3d.sum()
    recall, precision = hits / max(total_3d, 1), hits / total if total else np.nan
    return {"error": error[:, 0], "mismatch": error[:, 1], "response": correlation, "anchored": anchored, "wrong_error": wrong_error,
            "wrong_response": wrong_correlation, "flips": flips.sum(axis=1), "recall": recall, "precision": precision,
            "f1": 2 * hits / max(total + total_3d, 1), "run_a_error": rd.scale_by_scale_error(prediction_a, reference_a)[0]}


def change_sign(states, reference):
    return (margin(states) > 0) != (margin(reference) > 0)


def bootstrap(values, n_samples=10000, seed=0):
    """95% interval of the mean over skins."""
    rng = np.random.default_rng(seed)
    return np.percentile(values[rng.integers(0, len(values), (n_samples, len(values)))].mean(axis=1), [2.5, 97.5])


def holm(p_values):
    """Holm-corrected p values."""
    order = np.argsort(p_values)
    corrected, running = np.empty(len(p_values)), 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * p_values[index])
        corrected[index] = min(running, 1.0)
    return corrected


def evaluate(split, kind, reference="authors"):
    """Scores of all models; reference 'authors' or 'ours' (model C2 with its diffusion scalar)."""
    predictions = load_predictions(split, kind)
    if reference == "authors":
        reference_a, references = np.load(RUNS / "reduced_models_results.npz")["states_3d_a"], reference_states(split)
        repeated = np.repeat(reference_a[None], len(references), axis=0)
        predictions["0: 3D pattern of Run A"] = (reference_a, repeated)
    else:
        reference_a, references = load_predictions(split, "diffusion")["C2: own 3D solver"]
        predictions.pop("C2: own 3D solver")
        predictions["0: 3D pattern of Run A"] = (reference_a, np.repeat(reference_a[None], len(references), axis=0))
    scores = {name: score(*value, reference_a, references) for name, value in predictions.items()}
    baseline = scores["U: uniform (no geometry)"]["error"]
    names = [name for name in scores if not name.startswith("U:")]
    raw = []
    for name in names:
        difference = scores[name]["error"] - baseline
        raw.append(stats.wilcoxon(difference).pvalue if np.any(difference != 0) else 1.0)
        scores[name]["difference"], scores[name]["interval"] = difference.mean(), bootstrap(difference)
    for name, p_value, corrected in zip(names, raw, holm(np.array(raw))):
        scores[name]["p"], scores[name]["p_holm"] = p_value, corrected
    # geometry-only tests: (a) anchored error vs predicting no change, (b) response on the right skin vs on wrong skins
    no_change = scores["0: 3D pattern of Run A"]["error"]
    models = [name for name in names if not name.startswith("0:")]
    for key, differences in (("anchored", [scores[name]["anchored"] - no_change for name in models]),
                             ("response", [scores[name]["response"] - scores[name]["wrong_response"] for name in models])):
        corrected = holm(np.array([stats.wilcoxon(d).pvalue if np.any(np.abs(d) > 1e-12) else 1.0 for d in differences]))
        for name, difference, p_value in zip(models, differences, corrected):
            scores[name][f"{key}_difference"], scores[name][f"{key}_interval"], scores[name][f"{key}_p"] = difference.mean(), bootstrap(difference), p_value
    return scores


def print_geometry_table(scores):
    """Geometry response only, independent of how well a model fits Run A."""
    print(f"{'model':32s} | anchored E_sbs | minus 'no change' [95%]     p(Holm) | response r | minus wrong skin [95%]     p(Holm)")
    for name, s in sorted(scores.items(), key=lambda item: item[1]["anchored"].mean()):
        if "anchored_p" in s:
            a, r = s["anchored_interval"], s["response_interval"]
            print(f"{name:32s} | {100 * s['anchored'].mean():13.1f}% | {100 * s['anchored_difference']:+5.1f} [{100 * a[0]:+5.1f}, {100 * a[1]:+5.1f}]  {s['anchored_p']:8.2g} | "
                  f"{s['response'].mean():+10.2f} | {s['response_difference']:+.2f} [{r[0]:+.2f}, {r[1]:+.2f}]  {s['response_p']:8.2g}")
    print(f"{'(no change: Run A pattern)':32s} | {100 * scores['0: 3D pattern of Run A']['error'].mean():13.1f}%")


def print_table(scores):
    print(f"{'model':32s} | Run A | E_sbs | minus U [95% interval]      p(Holm) | wrong skin | response (wrong skin) | flips recall precision F1")
    for name, s in sorted(scores.items(), key=lambda item: item[1]["error"].mean()):
        compare = f"{100 * s['difference']:+5.1f} [{100 * s['interval'][0]:+5.1f}, {100 * s['interval'][1]:+5.1f}]  {s['p_holm']:8.3g}" if "p" in s else " " * 31
        print(f"{name:32s} | {100 * s['run_a_error']:4.1f}% | {100 * s['error'].mean():4.1f}% | {compare} | {100 * s['wrong_error'].mean():9.1f}% | "
              f"{s['response'].mean():+.2f} ({s['wrong_response'].mean():+.2f})         | {s['flips'].mean():4.1f}  {s['recall']:.2f}   {s['precision']:.2f}    {s['f1']:.2f}")


if __name__ == "__main__":
    import sys
    for reference in ("authors", "ours"):
        for kind in KINDS:
            print(f"\n=== {sys.argv[1]} skins | reference: {reference} 3D | scalar from {kind} ===")
            scores = evaluate(sys.argv[1], kind, reference)
            print_table(scores)
            print()
            print_geometry_table(scores)
