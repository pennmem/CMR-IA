# Fit checks

Scripts that run CMR-IA at one parameter set and plot the model against the data. They replace the `simuX_main` notebooks for checking fits; the old folders are only read.

## Use

1. Export a finished PSO run (from `Modeling/fitting/`):
   `conda run -n cmr python export_params.py <run_name>`
   This writes `fits/simu<simu>/<run_name>/params.json`.
2. Run the check (from any folder):
   `conda run -n cmr python simu1.py <run_name>`

Options:
- `--params FILE` uses a parameter JSON that is not a PSO run (it is copied into the run folder).
- `--set KEY=VALUE ...` overrides parameters, for example `--set thresh_rate=0`. The output goes to the subfolder `<run_name>/set_KEY=VALUE`.
- `--rerun` runs the model again, even if `result.parquet` exists.
- `--pdf` also saves PDF figures.

## Output (one folder per run)

Run names are `<simu>_<yymmdd>_<tag>`. The tag says what is special about the fit, for example `listref_win16`.

- `params.json`: the fitted parameters.
- `result.parquet`: the model output merged with the design (not tracked by git).
- `stats.json`: model statistics, fitting targets and the error.
- `figures/fit.png`: model against data, weighted residuals and parameters.
- `figures/diagnostics.png`: csim, threshold and response rates over the test.

## Fits so far

Names are `<simu>_<yymmdd>_v<N>_<rule>_<noise>_<other>`. A higher `v` is a later step, not always a better fit. Compare errors only under the same loss.

- `listref`: the criterion follows the mean match of the studied items (`thresh_ref` 1), fixed noise.
- `plateau`: the criterion goes from a start value to a plateau (`thresh_ref` 2).
- `noise-fixed`, `noise-crit`, `noise-csim`: the noise SD is constant, or proportional to the criterion or to the csim (`thresh_noise` 0, 1, 2).
- `refined`: local or global search outside the PSO.

| Simulation | Current fit | Best listref fit | Fixed noise with plateau |
|---|---|---|---|
| 1 | `1_261225_v4_plateau_noise-csim_guard-gap_ring10` | `1_261223_v1_listref` | not fitted with the PSO |
| 2 | `2_261224_v4_plateau_noise-csim` | `2_261223_v2_listref_quarter-loss` | not fitted |
| 2b | `2b_261225_v2_plateau_noise-csim` | `2b_261222_v1_listref` | not fitted |
| 3 | `3_261224_v3_plateau_noise-csim` | `3_261223_v1_listref_win16` | `3_261224_v4_plateau_noise-fixed` |
| 4 | `4_261225_v1_plateau_noise-csim_refined` | none | not fitted |
| 4lsa | `4lsa_261226_v1_plateau_noise-csim` (better than v2) | none | not fitted with the PSO |
| S2 | `S2_261226_v2_plateau_noise-csim_narrow` | none | not fitted |

## Scripts

- `common.py`: arguments, parameter loading, cached model runs and plot helpers.
- `simu1.py`: Simulation 1 (continuous item recognition, Experiment 1).
- `simu2.py`: Simulation 2 (continuous item recognition, Schwartz design): ROC and zROC of adjacent and remote items.
- `simu2b.py`: Simulation 2b (associative recognition, Osth design).
- `simu3.py`: Simulation 3 (item and associative continuous recognition, Hockley design): HR, FAR and d' by lag, penalties of the objective.
- `simu4.py`: Simulation 4 (item recognition, word-frequency effect; the version with criteria shift and elevated attention). It also checks runs of `4lsa` (LSA matrix, elevated attention, no criteria shift), whose names start with `4lsa` and whose folders are in `simu4lsa/`.
- `simuS2.py`: Simulation S2 (successive recognition, item and pair tests): yes rates of Test 1 and Test 2 and Yule's Q by condition.

Model rates are computed from `p_yes`, the probability of a "yes" over the threshold noise, as in the fitting objective. A cached `result.parquet` without `p_yes` (made by an older model version) is run again automatically.
