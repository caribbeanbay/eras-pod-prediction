# Nursing notes and day-specific ERAS prediction

The primary question is whether nursing documentation adds information when structured time series and five types of physician notes are already available. The physician-only comparator was implemented later, so the contrast is exploratory. The design uses end-of-day inputs and temporally separated cohorts. It cannot establish when a note first became available to a clinical team.

## Start with the paired comparison

| Concept | Implementation |
|---|---|
| Eligible input sources | [Document construction](../src/stage3_multirecord_v1_20261120/records.py) groups physician forms by episode and date. [Daily input assembly](../src/stage3_multirecord_v1_20261120/c_only/inputs.py) combines operative, inpatient initial, inpatient progress, outpatient initial, and outpatient follow-up documentation with nursing notes. |
| Physician-only comparator | [scope_inputs.py](../src/stage3_note_scope/scope_inputs.py) removes nursing rows and cached views before reusing the document assembly code. |
| Shared structured input and text heads | [scope_models.py](../src/stage3_note_scope/scope_models.py) fits the physician branch and combines its scores with the structured GRU. [scope_run.py](../src/stage3_note_scope/scope_run.py) checks the matched upstream runs and coordinates training and evaluation. |
| Primary encoder | [KLUE-BERT pipeline](../src/stage3_multirecord_v1_20261120/c_only/pipeline.py) and [comparison driver](../src/multirecord_compare/driver.py) provide the mixed-note reference and shared structured predictions. |
| Secondary encoder | [Split reader and encoder](../src/stage3_exaone_c/compare_split.py), [EXAONE embedding code](../src/stage3_exaone_c/encoder_exaone.py), [archive checks](../src/stage3_exaone_fusion/archive.py) and [fusion runner](../src/stage3_exaone_fusion/run_compare.py). A frozen encoder generates features without a prompt. The downstream classifiers and fusion heads are fitted. |
| Paired inference | [scope_metrics.py](../src/stage3_note_scope/scope_metrics.py) checks alignment and calculates mixed minus physician-only estimates and paired bootstrap differences. [comparison.py](../src/stage3_exaone_fusion/comparison.py) defines the AP family. [stats.py](../src/multirecord_compare/stats.py) implements the patient-level resampling interface, support checks and Holm correction. |
| Calibration | [Calibration functions](../src/table4_calibration_backend.py) reuse the checked numerical routines through [bootstrap helpers](../src/table23_bootstrap.py). [Panel construction](../src/calibration_panels.py) maps both note scopes to the historical binning interface and rejects values on withheld bins. |
| Explanations | [Structured baselines](../src/stage12_refit_xai.py), [masking](../src/multirecord_compare/masking.py), [fusion replay](../src/fusion_xai_review/fusions.py) and [frozen encoder masking](../src/fusion_xai_review/awq_mask.py). |
| Figures | [Design drawing and synthetic plot examples](../src/figures/note_scope/README.md) for Figures 1–5. |

### Naming and estimands

In the older training code, `G` means structured GRU, `A` means nursing notes alone and `C` denotes the combined record stream in the multirecord implementation. `G+A` in the historical comparison is **not** the physician-only comparator. The paper's contrast is structured plus physician plus nursing versus structured plus physician. Read the `physician` and `mixed` fields in the note-scope modules for that contrast.

The three landmarks are DG/PPG day 2 and TG/PG days 3 and 4. Each encoder has its own family of six average-precision comparisons across validation and test. The family size stays fixed when a comparison is withheld. A positive point difference alone does not establish an improvement. The newer comparison does not test whether one encoder is superior to the other.

## Verify the source distribution

Use Python 3.11 or newer in a fresh checkout. Run from the repository root.

```bash
python -I -B tools/prepare_public_release.py
python -I -B tools/restore_legacy_layout.py --check-only
python -m pip install -r requirements-synthetic.txt
python -I -B tests/test_note_scope_release.py -v
```

The first two commands check the distribution and historical path map without starting a study workflow. The test uses generated arrays, small standalone functions and six numerical source signatures. It runs on CPU without clinical files, pretrained weights or a GPU. See the [figure examples](../src/figures/note_scope/README.md) for separate plotting dependencies.

## Reproduction boundaries

- The new modules retain their study-relative source paths. The historical modules use [the compatibility layout](SOURCE_LAYOUT.md). The two shell scripts referenced by source signatures are included as source only. A controlled installation would restore the legacy layout before running the research modules. Do not place this distribution over an existing study checkout.
- The Linux research workflow depends on an approved input mapping, historical study metadata, fold assignments and environment-specific bindings. The split EXAONE path uses separate reader and AWQ worker environments. Keep the source and input checks in place. The standalone refit verifies a tag from the original institutional history that is absent from this distribution.
- The release contains algorithms, selected orchestration code and synthetic demonstrations. It excludes hospital data acquisition and mappings, clinical records, fitted weights, cached embeddings, predictions, private reader archives, run receipts, study-specific table export and review tools, and submitted outputs. Some internal modules can only run in the original environment. A successful source or example check does not reproduce the study estimates.
- Historical figure commands and the older ten-workflow launcher remain available for their original tasks. Use the modules above to inspect the new analysis. See [release scope](RELEASE_AND_MODEL_POLICY.md) and [third-party dependencies](../THIRD_PARTY_NOTICES.md).
