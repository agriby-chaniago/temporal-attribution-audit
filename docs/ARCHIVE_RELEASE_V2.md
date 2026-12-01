# Version 2.0.0 archive scope

Release preparation date: **1 December 2026**.

This version records the current fixed-target attention-ranking audit. It
preserves the dates, bytes and exploratory status of the original experiments.
It does not rerun training, inference, intervention, bootstrap or notebooks.

## Included evidence

- Two encoders, two separately trained datasets, twenty seeds per bank and five
  subject-grouped folds, with inventories for 400 checkpoint identities.
- Completed replication source and selected stored summaries, including the
  eight original primary own-minus-transferred contrasts.
- Notebook-25 source and selected aggregate selection/dose follow-up outputs.
- Original protocols, execution amendments, inventory hashes and publication
  ledgers. A manifest can describe local files that are intentionally not public.

NewHandPD seeds 0–2 remain discovery. Its primary replication uses seeds 3–19
in both ranking roles. UCI-SST uses all twenty new seeds. Public archiving now
does not retroactively preregister the work.

## Publication boundary

The archive contains the tracked code repository at the release tag. It excludes
unpublished manuscript projects and author notes. Raw recordings, processed
signal caches, checkpoint weights and large pair-level tables remain excluded.
The release is suitable for inspecting code, summaries and provenance. It is
not sufficient for independent exact forward replay from a fresh clone.

The [artifact-scope statement](PUBLIC_ARTIFACTS.md),
[availability ledger](ARTIFACT_AVAILABILITY.csv),
[original-file hash ledger](PUBLISHED_FILE_HASHES.csv), and
[selection/dose index](SELECTION_DOSE_FOLLOWUP.md) identify what is present.
Inventories are not checkpoint weights.

## Version identity and citation

- GitHub release: <https://github.com/agriby-chaniago/temporal-attribution-audit/releases/tag/v2.0.0>.
- Verified version DOI: <https://doi.org/10.5281/zenodo.24706598>.
- Existing Zenodo concept: <https://doi.org/10.5281/zenodo.22763717>.
- Historical version v1.0.0: <https://doi.org/10.5281/zenodo.22763718>.

Zenodo ingestion finished on 1 December 2026. The deposited ZIP was downloaded
and its MD5 checked against the API record. All 745 files match the proposed
public release byte for byte, with no missing or extra files. The exact code
commit is `36b7a32d132c5fd5048b319661cce8ab81bf59c4`.
[The post-publication receipt](ZENODO_RELEASE_V2_RECEIPT.json) is recorded on the
main branch after the immutable release tag. It is not claimed to have been
included in its own archived release. The old DOI still identifies the
historical archive.

Software v2.0.0 and private manuscript V17 are different version systems.
Formatting the manuscript does not create new scientific results.

## Licences and credits

Code retains MIT; results, figures and documentation retain CC BY 4.0.
Dataset and third-party terms remain in force. The software creator credit
continues the prior maintainer deposit and does not assert manuscript CRediT
roles or author clearance.
