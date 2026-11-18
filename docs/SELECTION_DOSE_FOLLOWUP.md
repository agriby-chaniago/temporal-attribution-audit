# Completed selection and dose follow-up

Publication: **18 November 2026**. Original run completion:
**2026-11-12T09:00:36.282425+00:00**. These dates have different meanings. This
publication does not rerun the notebook or retrospectively preregister it.

## Original source and execution record

- [Executed notebook 25](../notebooks/25_selection_dose_sensitivity.ipynb).
- [Notebook builder](../scripts/build_nb_25_selection_sensitivity.py).
- [Dated exploratory protocol](../plans/attention_selection_sensitivity_20261112/PROTOCOL.md).
- [Analysis specification](../plans/attention_selection_sensitivity_20261112/analysis_spec.json).
- [Parent-run input pins](../plans/attention_selection_sensitivity_20261112/source_pins.json).
- [Loader repair verification](../plans/attention_selection_sensitivity_20261112/validation/path_loader_repair.json).

The plan README and preparation reports describe their original preparation
state. The completed notebook and manifest are the later execution record. The
original `ROOT[item['path']]` loader error was repaired before the completed run;
the failed source and notebook are preserved under `repair_archive/`. No
executed notebook cell, output or original result file was edited for publication.

## Completed output

Analysis ID:
`6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54`.

All links below refer to the original directory and original bytes.

| Purpose | Stored output |
|---|---|
| Completion, input/source identities and all output hashes | [analysis_manifest.json](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/analysis_manifest.json) |
| Alignment checks | [alignment_checks.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/alignment_checks.csv) |
| Original eight-result agreement | [baseline_replay.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/baseline_replay.csv) |
| Failure by control role | [eligibility_flow.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/eligibility_flow.csv) |
| Eligible/excluded covariate summaries | [eligibility_characteristics.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/eligibility_characteristics.csv) |
| Marginal overlap diagnostics | [marginal_overlap.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/marginal_overlap.csv) |
| Assumed excluded mean needed for zero planned mean | [tipping_points.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/tipping_points.csv) |
| Illustrative completion scenarios | [missing_mean_scenarios.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/missing_mean_scenarios.csv) |
| Assumption-indexed normalized ranges | [normalized_bounds.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/normalized_bounds.csv) |
| Dose-restricted and nested-support means | [dose_support_estimates.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/dose_support_estimates.csv) |
| Paired changes under restriction | [dose_support_contrasts.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/dose_support_contrasts.csv) |
| Real/transfer/own effects on common placebo support | [common_support_placebo.csv](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/common_support_placebo.csv) |
| Saved editable plots | [figures/](../results/attention_selection_sensitivity/6a657d92408109eb4d3c5851af11679cc25700dc441492679affdbf9efd9aa54/figures) |

The manifest's `scientific_statistics_computed: true` describes the researcher's
completed run. The publication check's `scientific_estimates_recomputed: false`
describes this Git update. These statements do not conflict.

## Interpretation and omissions

The primary estimand remains eligible-pair, subject-balanced mean D with the
original eight-test Holm family. The follow-up adds no primary test. All-planned
completion requires explicit assumptions about hypothetical completed controls.
Its normalized ranges are not confidence intervals or estimates of actual
excluded-pair effects. Dose restriction changes composition as well as dose.
Common-pair placebo summaries do not establish causal source-specific information.

The following remain local: `dose_geometry_per_pair.csv`, `nested_support.csv`,
`subject_planned_components.csv`, all stage-cache duplicates, and the incomplete
loader-attempt directory. The aggregate publication is selected by file role,
not by favorable results. Detailed upstream pair/background tables required to
recompute the follow-up are not all public. Complete model replay and a new
Zenodo archive remain on hold.
