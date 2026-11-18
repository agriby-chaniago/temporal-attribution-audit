# Additional selection and dose sensitivity

Prepared 12 November 2026. The replication outcomes were already known when
this plan was written. This is additional exploratory analysis. It is not a
public preregistration and does not change the historical status of any run.
The original eight primary contrasts and their Holm adjustment remain frozen.

## Questions and scope

The existing primary estimand is the mean own-minus-transferred intervention
advantage, D, on pairs with complete own and transferred matched controls.
It averages sources within target, targets within recording, recordings within
subject, and then subjects equally. Each dataset and architecture/replacement
stratum is reported separately.

This follow-up asks:

1. Which observed characteristics and nested units differ between eligible and
   excluded pairs?
2. Under explicit hypothetical assumptions about comparisons without complete
   controls, how sensitive is an all-planned mean to the unobserved effects?
3. How do estimates and intervals change when the dose restriction also changes
   the subjects, recordings, targets and sources retained?
4. What do real-ranking and placebo summaries show on their common eligible
   support, rather than on two different populations of pairs?

These questions do not require training, model forward passes, checkpoint
loading, new matching searches, or new interventions. They use stored tables.
The researcher, not the preparation agent, runs the notebook and bootstrap.
The full public reproduction release remains on hold.

## Frozen inputs

`source_pins.json` records two completed resume runs with their original design,
runtime and execution identities. Every required file is pinned by SHA-256.
The notebook reads these paths, not a mutable latest-run pointer.

- NewHandPD uses the existing new-seed replication subset: target and source
  seeds 3–19. Discovery seeds 0–2 remain excluded from this analysis subset.
- UCI-SST uses the existing primary subset, seeds 0–19.
- Each complete bank has two architectures and five folds for each seed.
- The directed source schedule, subject split, temporal grid, four intervention
  budgets, replacements, backgrounds and matching gates are unchanged.
- Both replacements remain separate strata. No setting is selected by its result.

The input set consists of record and checkpoint inventories, directed schedules,
pair summaries, placebo summaries, dose/background rows, and the saved primary,
secondary, coverage and balance tables. The inventories identify checkpoints;
this notebook does not verify their weights by running them.

Alignment must verify completion status, hashes, bank identities, record and
subject identities, labels, fold, target/source checkpoint identity, seed,
schedule, temporal grid, replacement, budget and donor repeat. Duplicate or
missing budget/background rows stop execution. Original D, normalized D_H,
eligibility and dose-gate algebra must agree with the stored summaries.

## Stage 1: replay and selection diagnostics

Recompute the original conditional mean and subject-bootstrap interval for D
using the original 5,000 draws and seed 2102. Compare estimates, interval limits
and denominators against the original table. Numerical replay tolerance is
absolute and relative 1e-8; it is a verification tolerance, not an effect-size
threshold. Stop on disagreement. This replay creates no new primary test.

Replay the saved eligible–excluded means and standardized differences using
the original separately normalized hierarchical weights. Also report a second
descriptive comparison that conditions the all-planned weights on each group.
The two weightings answer different descriptive questions.

Features are duration, patch count, confidence, normalized attention entropy,
maximum attention mass, mean transferred-mask RMS, maximum relative dose gap,
mean mask overlap, and label. Some are properties of the proposed intervention,
not baseline demographic covariates. Age is not inferred from subject names or
fabricated when absent from these pinned tables.

Report planned and eligible counts at subject, recording and record-target
levels, including units without any eligible source. Report excluded values
outside the eligible observed range for each feature. These are marginal
diagnostics. They neither establish multivariate overlap nor justify a
missing-at-random assumption.

No propensity model, inverse-probability weighting or automatic bias correction
is fitted. The incomplete-control outcome is not assumed identifiable from the
available covariates.

## Stage 2: assumption-indexed selection sensitivity

The hypothetical all-planned estimand is distinct from the original eligible
estimand. It retains every scheduled pair in the analysis subset, including
entirely excluded record-targets and subjects.

For each stratum let w_si be the original hierarchical weight calculated on
**all planned pairs** for subject s. These weights sum to one within each
subject. Let O_si indicate a complete, finite observed endpoint. Define

    A_s = sum_i w_si O_si D_si
    M_s = sum_i w_si (1 - O_si)
    theta(c) = mean_s [A_s + M_s c].

The sensitivity assigns a common assumed mean c to the unobserved comparisons
within each subject. It does not estimate c, assert that individual missing
effects are identical, or infer MAR. The observed planned-weight contribution
mean(A_s) is not the original conditional eligible mean. Report both separately.
Raw pair coverage must not substitute for mean(M_s).

The missing comparison must be understood as a hypothetical completion of the
original matched-control protocol. A failed search does not provide the control
response needed to observe D. The analysis does not assert that valid controls
exist for every failed pair. Without that assumption the original eligible
estimand remains the directly supported target.

### Raw endpoint

Raw logit-AOPC D has no universal finite bound. Report A, M and the zero-crossing
assumed missing mean `c_zero = -mean(A_s)/mean(M_s)` when missing mass is positive.
This is the assumption needed to move the hypothetical all-planned mean to zero.
It is not an estimated excluded-pair effect or a proof that selection is harmless.

Plot c at [-5, -2, -1, -0.5, 0, 0.5, 1, 2, 5] logit-AOPC. These coordinates are
illustrative. They are not practical-benefit thresholds, plausible-effect limits,
or a data-chosen range. The reported coefficients and zero crossing remain useful
when the crossing lies outside this plotting range.

### Normalized endpoint

The existing sensitivity defines H=(T-R)/(T+R), with denominator above 1e-8, and
D_H=H_own-H_transferred. Nonnegative T and R imply D_H lies in [-2,2].

Give the corresponding scenarios and [mean(A_s-2M_s), mean(A_s+2M_s)]. This is
bounded sensitivity for a **different, hypothetical normalized estimand**. It
requires a defined completed-control H denominator for every planned pair.
Eligible comparisons with undefined H also contribute to missing normalized
mass. These bounds do not bound raw primary D.

Report bootstrap intervals for the lower and upper endpoints separately. An
outer envelope from their limits is descriptive; do not call it a calibrated
simultaneous confidence set. The zero-crossing ratio interval can be undefined
when too many bootstrap draws have no missing mass.

## Stage 3: dose and composition

Stream the stored per-budget/background dose table. Check the original formula

    relative_gap = abs(RMS_own - RMS_transferred)
                   / max(RMS_own, RMS_transferred, 1e-8).

The pair-level gate uses the maximum gap over all four budgets and all relevant
backgrounds. Keep the original 5% restriction exactly. Additional exploratory
calipers are 2.5%, 10%, 20%, 50%, and 100%. The full grid is fixed in the builder;
none is chosen because its interval excludes zero.

For each caliper and endpoint D/D_H report:

- All complete eligible pairs.
- All complete pairs on the subjects retained by the dose restriction.
- All complete pairs on the retained subject–recording–target cells.
- Pairs that pass the dose restriction.

Report estimates, intervals and pair/record/subject/target-seed counts. Recompute
the hierarchy within each declared support. Report paired subject contrasts of
the restricted estimate against the two common-support references. Replay the
saved 5% D estimate and interval with the original draws.

These comparisons help describe subject/cell composition and the remaining
restriction. They do not isolate a causal dose effect: sources within retained
cells can still change. A smaller subset can change point estimates and precision
at the same time. Neither CI overlap nor a change in significance identifies
the explanation for those changes.

Retain per-pair maximum dose gap, mean Jaccard overlap, transferred RMS, number
of budget/background points and direct own–transferred identical-geometry flag.
Own and transferred masks each have controls matched to themselves; they are
not thereby directly matched to each other. No new control search is performed.

## Stage 4: common-support placebo summaries

Use the intersection with complete real-ranking and placebo controls for each
placebo construction. Verify full pair identities before joining. Recover
G_placebo = G_transferred - (G_real - G_placebo) from the stored contrast.

On the intersection report D, G_own, G_transferred, G_placebo and real-minus-
placebo. Also report the first three endpoints on the full real-complete support.
Replay the saved real-minus-placebo mean and CI with the original draws.

This makes support changes visible. It does not isolate an effect of comparator
choice, establish source-specific information in every stratum, or prove that
the JSD–absolute-swap association exceeds a mechanical placebo association.

## Uncertainty and interpretation

New intervals use 5,000 diagnosis-stratified subject bootstrap draws, seed 2502.
The same counts are reused within a cohort to preserve pairing. All nested pairs
for a resampled subject stay together. The conditional mean hierarchy is
recalculated on each declared support before applying subject multiplicities.

Intervals require at least ten represented subjects and at least 95% finite
draws. Otherwise report the estimate and support with an insufficient-support
status; do not force a numerical CI. New intervals are nominal pointwise 95%
intervals without multiplicity correction. No new p-values are generated.

Uncertainty remains conditional on the fitted banks, fixed splits, directed
schedules and matching outcomes. It does not cover a population of training
seeds, alternative folds, replacement validity, or unseen cohorts.

A scenario whose interval includes zero does not prove equivalence. A scenario
whose interval stays positive does not prove that excluded comparisons follow
the scenario. A positive complete-support effect is not automatically a
whole-schedule, clinical, or causal effect.

## Execution, preservation and follow-up

Only notebook 25 is needed. Notebooks 19–24 and all original result directories
remain unchanged. Output is written under a new identity in
`results/attention_selection_sensitivity/`.

Stage receipts contain file hashes. Run All after interruption verifies inputs
and reuses completed stages. The unfinished stage repeats. Loading and input
hash checks repeat after restart. No progress is claimed within an unfinished
dose stage. A live second kernel is rejected. Do not run two copies concurrently.

Do not revise manuscript claims until completion, alignment, original replay,
support and sensitivity outputs have been inspected. Treat the new results as
additional exploratory evidence, including results that weaken the current story.
No automatic manuscript edit, public release or Zenodo update is part of this run.

## Methodological sources

- Lee KJ, Carlin JB, Simpson JA, Moreno-Betancur M. *Assumptions and analysis
  planning in studies with missing data in multiple variables: moving beyond
  the MCAR/MAR/MNAR classification.* International Journal of Epidemiology
  52 (2023), 1268–1275. https://doi.org/10.1093/ije/dyad008.
  This supports making nonidentification and sensitivity assumptions explicit.
  It does not establish that missing matched controls satisfy MAR or validate
  this study's custom completion estimand.
- Loy A, Korobova J. *Bootstrapping Clustered Data in R using lmeresampler.*
  The R Journal 14(4) (2022), 103–120. https://doi.org/10.32614/RJ-2023-015.
  [Publisher article](https://journal.r-project.org/articles/RJ-2023-015/).
  This supports respecting cluster structure. The present subject-conditional
  estimator and its planned-support sensitivity are defined above, rather than
  attributed to that software article.

The custom estimands and completion scenarios are operational definitions for
this follow-up. They are not presented as established named methods from either
reference. No bibliography or manuscript was modified during preparation.
