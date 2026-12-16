# Smart-meter coverage correction: result-producing code

This repository holds only the scripts that produce the results reported in the paper, together with the modules they import. Figure and plotting scripts are not included. The associated paper is under review.

## Scripts

| Script | Purpose |
|---|---|
| `src/ablation.py` | Ablation of the protocol's design decisions, and full performance metrics. |
| `src/clip_check.py` | Clipped-residual check for Section 3.3 (current pipeline, sweep_v3 settings, T = 1800 s). |
| `src/compare_models.py` | Comparative analysis across estimators. |
| `src/correction.py` | Part A: a coverage-correction operator that maps a disclosure figure measured at a household's native instrumentation coverage to its full-coverage equivalent, so figures from datasets at different coverage become comparable. |
| `src/defense.py` | Part B: evaluate a Laplace (differential-privacy) meter defense UNDER the coverage sweep, to show that a defense's apparent protection depends on instrumentation coverage. |
| `src/defense_analyze.py` | Part B analysis: does a Laplace meter defense's apparent protection depend on coverage? |
| `src/defense_noclip_numbers.py` | Freeze every number the paper states about the unclipped Laplace defence. |
| `src/defense_utility.py` | Utility cost of the Laplace meter defence, at every coverage level and privacy budget. |
| `src/endpoint_check.py` | Endpoint check for the coverage interpolation with the current pipeline (sweep_v3 settings). |
| `src/gap_check.py` | Why ablation A3 (unrecorded blocks treated as unused) changes no value (Section 5.5). |
| `src/loaders.py` | Dataset loaders. Each returns a `House`, so the analysis code never learns which dataset it is looking at. |
| `src/privacy_curve.py` | Recoverability of appliance state from aggregate smart meter readings, as a function of the meter's reporting interval. |
| `src/rebuild_sweep.py` | Rebuild the 25-household sweep table from the per-household result files. |
| `src/survey_coverage.py` | Measure instrumentation coverage for every household in the study. |
| `src/sweep_all.py` | Regenerate the coverage sweep for all 25 households with one pipeline, in one run. |
| `src/tabulate_v3.py` | Build the sweep table from results/sweep_v3/ and recompute every headline number. |
| `src/theory_check.py` | Empirical test of the detectability argument in the proposed methodology. |
| `kaggle/run_template.py` | Kaggle runner: unclipped Laplace defence, five budgets, for the households in KEYS. |

## Data

The household datasets are not redistributed here; `src/loaders.py` reads each from its own release, under its own licence.
