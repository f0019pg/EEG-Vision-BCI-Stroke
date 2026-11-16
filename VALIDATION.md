# Release validation

Validation date: 16 November 2026. Private source hashes, manifests, detailed comparisons and outputs are retained in the authors' local archive. They are not included here because they contain study paths and participant-level information.

| Component | Check performed | Result and boundary |
|---|---|---|
| Public sources | Python syntax, obvious private paths, credential-shaped strings and forbidden data file types | Passed; a manual source review complements the static scan |
| Decoder definitions | Preserved model/QC functions and calibrated fold assignments compared with the verified source implementation | Matched; includes both reviewed calibration discontinuity cases |
| Signal preprocessing | Batched FIR filtering compared with scalar MNE filtering; covariance outputs compared | Relative discrepancies approximately 8.1×10⁻¹⁶ and 1.1×10⁻¹⁵, respectively |
| Tables 2 and 3 | All final 88-session summaries and participant-level comparison statistics reconstructed from stored outputs | Means, SDs, Friedman/randomization/exact/Holm statistics matched to numerical tolerance 10⁻¹² |
| Final Rest integrity correction | Reviewed interval mask and saved prediction reconstruction | The 50-window exclusion and corrected specificity/balanced-accuracy outputs matched |
| Figure 4 renderer | Portable rendering compared with the final approved image | PNG pixel-identical at 5100×2220 pixels in the tested environment |
| Clinical analysis | 72 selected participant/outcome rows checked against the author-designated workbook; summaries, test choices, CIs and exact sensitivities recalculated | Matched the confirmed analysis; the historical clinical production script was not recovered, so its test policy is explicitly reconstructed |
| Figure 9 | Section A and total66 calculations, each with 320 correlations, rerun from confirmed inputs | Matched exact permutation p values, FDR values, rho values and rendered colors; no BH-significant correlations in either family |
| Longitudinal-to-correlation adapter | All 384 participant/feature values reconstructed from the verified phase arrays over 0–1.5 s | Maximum difference from workbook-derived values ≤3.52×10⁻⁷ dB; participant ranks and both 320-test correlation families matched |
| Figures 6 and 7 | 88 metric files reread and hash checked; participant phase arrays and all 1,061 observed cluster records recalculated | Phase arrays matched exactly; all cluster results matched; independently recomputed 64×32 null maxima agreed |
| Figure 8 | Current manuscript raster compared with archived layouts; alternative generated from verified phase topography arrays | Exact historical raster-producing analysis run remains unconfirmed. The alternative is labelled separately and must not be presented as an identical reconstruction |
| Upstream EEG producers | Retained cleaning and v15 metric-production functions/classes compared by AST | Identical scientific definitions with path/config adaptations; entire raw cleaning/ICA/TFR production was not rerun during packaging |
| Acquisition / robotic controller | Configuration changes and syntax checked | Hardware was not connected or operated. This is not a clinical-device deployment validation |
| Vision F1 | Available runtime source and author-confirmed evaluation description documented | Original weights, test split and F1-generating output were not available as a complete reproducible package |

## What this does not claim

The packaging checks are not a new full-cohort six-model training run, a fresh rereading of every hospital assessment sheet, or an independent reconstruction of the vision evaluation. The manuscript's adopted session/phase definitions remain explicit inputs. Regenerating cleaned sessions can change phase indexing and therefore requires reconciliation before the new outputs replace reviewed caches.

Figure 9's verified EEG feature export uses an inclusive 0–1.5-s interval. Figure 6/7 maps and the Figure 8 alternative use 0–2 s. Those inputs must not be substituted for one another simply because they are derived from the same recordings.

To check a downloaded source tree without loading private data or hardware, run:

```sh
python tools/check_release.py
```

Use the analysis READMEs for numerical checks and the recorded environments. Successful static validation alone does not establish agreement with the manuscript.
