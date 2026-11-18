# Preparation status — 12 November 2026

## Completed

- Separate builder and new notebook 25 created.
- Exploratory protocol, fixed configuration and input pins documented.
- Synthetic helper checks passed.
- Synthetic four-stage integration checks passed with 420 assertions/checks.
  Fake CSVs were created only in a temporary directory and removed afterward.
- Notebook schema and all nine code-cell syntax checks passed.
- Static name inspection found no unresolved global names.
- Every code cell is unexecuted and has no output.
- Builder, specification and input-pin bindings match the generated notebook.
- All 24 pinned parent input file checksums and sizes match.
- All 2,004 protected preexisting files match the before-work snapshot.
  These include 43 existing notebooks and the V11 manuscript files.

## Not performed

- No analysis of study outcomes, bootstrap of study subjects, model inference,
  intervention, matching search, training or calibration.
- No manuscript or original notebook update.
- No new scientific result or claim of corrected selection bias.
- No public reproduction release, fresh-environment replay, GitHub publication
  or Zenodo update.

## Awaiting researcher execution

Run All on `notebooks/25_selection_dose_sensitivity.ipynb` with the project
Python 3.11 kernel. The notebook will first align pinned inputs and replay the
original estimator. It then performs the new exploratory sensitivity work.

After completion, inspect the manifest, alignment checks, replay, coverage and
scenario tables before deciding whether any manuscript interpretation changes.
The all-planned completion scenarios are assumptions, not observed missing effects.

Validation evidence is in `validation/`. The 420 checks describe artificial
fixtures only. Successful preparation is not evidence that the research run has
completed, that every runtime input assertion will pass, or that the sensitivity
supports the existing conclusions.
