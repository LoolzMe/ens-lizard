# Plan: more models for geometry-induced diffusion

Status: all models run, see `03_model_comparison.ipynb` and `PROTOCOL_03.md`.

**Update 2026-12-20.** The follow-up is in `04_why_one_value_per_scale_fails.ipynb` (why models 1a, 2, 6, 7, C1 cannot work) and `05_physical_geometry_to_scale_model.ipynb`
(the accurate route: full diffusion tensor, then about 34 values per scale). Two open points of this plan are now closed:
- The factor 0.4-0.7 has two sources: the recipe with clamped cores is 1.4 times too fast, and the authors' executable is 0.727 times the nominal constants on flat slabs.
- The 1.5x larger border-to-border variation comes from the executable, which does not keep the no-flux condition on slopes.

## Corrected starting point (2026-12-18)
The pure-diffusion probe of notebook 02b ran with the solver's growth at 0.5, but was compared with models at growth 1.
Repeating it on Run A with growth 1 gives exactly 4x slower exchange. Speed factor that matches 3D pure diffusion:

| description | growth 0.5 (as published in 02b) | growth 1 (correct) | fitted on the RD pattern of Run A |
|---|---|---|---|
| 2D pixel, flat | 1.63 | 0.41 | 0.50 |
| 2D pixel, slope-corrected | 2.05 | 0.51 | not run |
| per-scale, flat | 1.78 | 0.50 | 0.40 |
| per-scale, slope-corrected | 2.36 | 0.67 | 0.53 |

So diffusion and RD need similar couplings; the "4.6x weaker in the RD regime" effect does not exist.
Still open: why the factor is 0.4-0.7 and not 1, and why 3D border-to-border variation is ~1.5x larger than ours
(that comparison used fitted speeds, so the growth error does not affect it).
That structure across the thickness is the missing ingredient is a hypothesis, not a result.

## Controls (first: they say what is achievable)
- **C1. Conductances inferred from 3D** (electrical impedance tomography): fit all G_ij directly to the 3D diffusion
  probes, giving the best result any one-value-per-scale model with static couplings could reach.
- **C2. Our own conservative 3D solver** (finite volumes): solve the same 3D problem with exact mass conservation, to see
  whether the geometric flips are physics or come from the authors' discretisation.

## Candidate models
| # | model | borrowed from | idea in one sentence | targets |
|---|---|---|---|---|
| 1 | Generalised Fick-Jacobs | ion channels, zeolites | Replace D by a local D(slope, curvature) that accounts for the detour material takes where the layer tilts or narrows. | border amplitude |
| 2 | Reactive conductances | catalyst pellets (Thiele modulus), neuron cable theory | Compute G_ij with each species' own decay included, so short-range u and v get different couplings from long-range w. | u, v decay before crossing a scale |
| 3 | Two-layer film | lubrication films, layered ocean models | Split the skin into coupled top and bottom sheets, so v can differ across the thickness. | thickness structure |
| 4 | Nested shells (MINC) | fractured oil reservoirs | Give each scale a core, a ring and a border compartment that exchange in series, instead of one well-mixed value. | structure inside scales |
| 5 | Couplings with memory | electrical impedance, quantum graphs | Let the flux between scales depend on past concentrations through a few exponentials obtained from the Dirichlet-to-Neumann map. | slow rings |
| 6 | Escape rates | dendritic spines, narrow-escape theory | Set the exchange rate between scales to the inverse mean time a random walker needs to cross the thin border. | border amplitude |
| 7 | Localisation landscape | Anderson localisation of electrons | Solve one steady problem on the skin whose valleys mark the true compartment borders and whose valley heights give their coupling strength. | scale outlines, border strength |
| 8 | Spectral multiscale basis (GMsFEM) | reservoir simulation | Describe each scale by its few slowest local diffusion modes instead of one average, adding modes until the result converges. | structure inside scales |
| 9 | Snapshot modes (POD) | turbulence | Extract the dominant 3D shapes inside a scale from Run A snapshots and evolve only their amplitudes. | all of the above, data-driven |
| 10 | Adjoint sensitivity | weather forecasting | Differentiate the final pattern with respect to every border height, to see which borders can flip which scales. | explains flips |
| 11 | Geometry-dependent Ising model | magnetism (4th project paper) | Treat scales as spins whose bond strengths depend on border conductance, and predict flips as changes of local field. | minimal model of flips |

## Protocol
1. **Gate 1, diffusion only:** match the 3D probes at growth 1 (border ratios: slope near 1, correlation above 0.93). Applies to 1, 3-9;
   model 2 is tested with linear decay switched on in the probe, 10 and 11 go directly to gate 2.
2. **Gate 2, full RD:** speed factor taken from the probe where possible, otherwise one scalar fitted on Run A; develop on skins 0-9.
3. **Final test:** 20 new skins (seeds 10-29), run once and used once, because skins 0-9 have now been used for many comparisons.
4. **Success:** E_sbs significantly below Model U (14.8% on skins 0-9), and flip recall above Model G's 0.16 at similar precision (0.65).

## Order
- **Round 1:** C1, 1, 2, 3 (C1 sets the ceiling; 1-3 each test one specific suspected cause).
- **Round 2:** C2, then 4 or 8 if C1 shows that one value per scale is not enough, or 6 and 7 if only the couplings are wrong.
- **Round 3:** 5, 9, 10, 11 as needed to explain what remains.

## Sources
- 1: Kalinay & Percus, https://link.aps.org/doi/10.1103/PhysRevE.78.021103 ; Martens et al., https://arxiv.org/abs/1102.4808 ; curved layers, https://arxiv.org/abs/1308.4460
- 4: multiple interacting continua, https://arxiv.org/abs/1502.03067
- 5: Dirichlet-to-Neumann maps on graphs, https://arxiv.org/abs/1907.03035
- 6: Holcman & Schuss, https://arxiv.org/abs/1202.2775 ; networks of compartments, https://arxiv.org/abs/2212.09179
- 7: Filoche & Mayboroda, https://pmc.ncbi.nlm.nih.gov/articles/PMC3443134 ; diffusion version, https://arxiv.org/abs/2112.13913
- 8: reaction-diffusion GMsFEM, https://arxiv.org/abs/2209.04495
- 11: lizard_project/Fourth_article_RD_Ising_model_2025.pdf
- 2, 3, 9, 10, C1, C2: standard methods, no specific paper looked up yet.
