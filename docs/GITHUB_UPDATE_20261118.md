# GitHub publication update — 18 November 2026

Base public commit: `624bf37835d4a93cb281d396b285c87a98e3ba15`.
This update publishes already completed follow-up work and synchronizes the
research/editorial status. Commit timestamps are actual publication times.
Original protocol dates, execution timestamps, result bytes and history remain
unchanged. No rebase, backdating, squash or force-push is used.

## Commit groups

1. **Selection/dose source and protocol:** the original repaired notebook builder,
   executed notebook 25, dated protocol/specification/pins, preparation validations
   and preserved loader-repair history. Only workflow documentation is updated;
   no existing research source or notebook content is changed.
2. **Completed aggregate results:** the original complete manifest, eleven
   top-level aggregate CSVs and twelve saved PDF/SVG figures. Publication/availability
   ledgers distinguish included summaries from local detailed outputs.
3. **Current interpretation and manuscript status:** updated entry points,
   follow-up index, experiment/publication timeline, evidence limits and private
   V16 editorial status. The draft itself is not uploaded.

## Checks performed for publication

- The repaired builder, analysis specification and input-pin hashes agree with
  the completed run manifest.
- All 60 declared completed-run output hashes match the local original files.
- The executed notebook validates against its schema; all nine code cells parse,
  have execution counts and contain no exception output.
- All 663 stored alignment checks passed. The stored eight-row baseline replay
  agrees with the original estimates/intervals within its declared tolerance.
- The published result CSV allowlist contains aggregate outputs without subject,
  record or raw identifying columns. Detailed subject/record tables stay local.
- Newly selected files pass the bounded size/type and credential-marker screens.
  These checks do not certify absence of every sensitive detail.
- Existing and newly selected original files are checked against the publication
  hash ledger. Publication documentation is outside that ledger to avoid
  self-referential hashes.

The detailed publication checks are in `REPOSITORY_UPDATE_20261118.json`.
This is stored-byte, schema and source-syntax verification. It is not an
independent scientific replay, clinical validation or journal acceptance check.

## Preserved boundaries

No builder, notebook, training, inference, intervention, scientific estimator or
bootstrap is run for this update. Notebook 25's manifest reports statistical
computation because the researcher executed it on 12 November; this update
only reads those completed outputs.

Incomplete execution attempts, stage-cache duplicates, subject/record tables,
upstream large intervention inputs, checkpoints, signal caches, unpublished
manuscripts, author notes and third-party guides are not added. Existing tracked
historical artifacts remain in history and are not silently rewritten.

Full public replay packaging remains on hold. No Zenodo release, DOI, GitHub
release or public preregistration is created. The November 16 slides retain their
own version; the current documentation does not claim they include every later
manuscript refinement.

## Verify stored publication bytes

```sh
python scripts/verify_published_artifacts.py
```

This verifies the original files listed in `PUBLISHED_FILE_HASHES.csv`. It does
not execute any research method. See `SELECTION_DOSE_FOLLOWUP.md` for the run
index and `PUBLIC_ARTIFACTS.md` for missing replay inputs.
