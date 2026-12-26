# Protocol for the model comparison (notebook 03)

Written 2026-12-18 11:09, before any of the new models was scored on colour patterns and before any result of the test
skins (seeds 10-29) was opened. Changes after this point are listed under "Deviations", with the reason.

## Data split
- **Calibration:** Run A, plus pure-diffusion runs. The only data used to set free numbers.
- **Development:** skins 0-9. Used for debugging and refining; already used in notebooks 02-02c, so scores on them are optimistic.
- **Test:** skins 10-29 (runs/T_test_seed_XXX). Opened once, by one script, after all model code and settings are frozen;
  the file hashes are stored next to the results. Geometry files may be read before (models need them as input); outputs may not.

## Equal treatment
- Same initial state, reactions, growth law, time span, scoring function for every model.
- Every model gets exactly one free scalar (a multiplier of its couplings), tuned on Run A with the same grid and criterion
  (E_sbs). Each model is also scored with its scalar taken from pure diffusion only (no pattern information).
- Structural choices (number of shells, modes, layers) are set by a rule stated in advance: largest size tested, not best score.
- Every model that is run is reported, including failures. No model is dropped because of its score.

## Scores (per skin, against the authors' 3D run on the same skin)
- **Primary: E_sbs**, difference to Model U on the same skin (Model U ignores geometry).
- Secondary: geometry response r = correlation over scales between the model's and the 3D solver's change of (v - u) relative to
  their own Run A; flip recall, precision and F1.

## Controls
- **No-geometry:** Model U, and the authors' own Run A pattern used as the prediction for every skin.
- **Wrong-geometry (negative control):** each model's prediction for skin s scored against the 3D run of another skin. A real
  geometric prediction must do better on the matching skin.
- **Ceiling:** our own 3D solver (C2), which has the full geometry.

## Statistics
- The skin is the unit of replication (n = 20), not the scale.
- Paired Wilcoxon signed-rank test against Model U, two-sided, Holm-corrected over all models; bootstrap 95% intervals over skins.
- Non-significant means "no difference shown", not "equal".

## Deviations
1. **Second reference added** (before any dev or test score was computed). On Run A's skin the authors' solver changes its pattern by
   42.6% E_sbs when 6 depth layers are replaced by 11, because its effective diffusion becomes ~3.2x slower; our own solver
   changes by 0.1%. The authors' 6-layer runs stay the primary reference, as planned. All models are also scored against our own
   3D solver (C2, scalar from pure diffusion), because that comparison isolates the error of the reduction itself.
2. **Ising model (11)** has three free numbers (B, J1, H), not one; all fitted on Run A. **Adjoint (10)** uses model 1a's scalar.
3. **C2 cannot act as a strict ceiling** against the authors' runs, because it differs from them already on Run A.
4. **Calibration fixes** (Run A only, before any dev or test score). Model 2's pure-diffusion calibration wrongly included decay and is
   now done without it. If a model's best scalar lies at an end of the scan, the scan is extended until it does not (all models).
5. **Geometry-only scores added** after seeing the development skins, before the test set was opened. Against the authors' runs E_sbs is
   dominated by each model's mismatch on Run A: copying Run A's pattern scores 13.7% on the development skins and beats almost
   every model. The primary score stays as declared; added are (a) the anchored error: reference's Run A pattern + the model's predicted
   change, tested against predicting no change, and (b) the geometry response r, tested against the same model on wrong skins.
   Both two-sided Wilcoxon over skins, Holm-corrected over models.

## Expectations written down before opening the test set
- Against our own 3D solver, 1b (Fick-Jacobs on the pixel grid) is clearly best, with r above 0.8.
- Against the authors' runs no model gets an anchored error clearly below "no change".
- One-value-per-scale models respond weakly (r below 0.4) against both references.
