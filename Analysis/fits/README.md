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
- `settings.json`: the fixed settings of the run. The scripts take the threshold rule from it. Older runs without this file are start -> plateau fits if they have a `c_start_*` parameter, and `listref` fits if not.
- `result.parquet`: the model output merged with the design (not tracked by git).
- `stats.json`: model statistics, fitting targets and the error.
- `figures/fit.png`: model against data, weighted residuals and parameters.
- `figures/diagnostics.png`: csim, threshold and response rates over the test.

## Fits so far

Names are `<simu>_<yymmdd>_v<N>_<rule>_<noise>_<other>`. A higher `v` is a later step, not always a better fit. Compare errors only under the same loss.

- `listref`: the criterion follows the mean match of the studied items (`thresh_ref` 1), fixed noise.
- `plateau`: the criterion goes from a start value to a plateau (`thresh_ref` 2).
- `recursive`: the criterion is c times the running mean of csim (`thresh_ref` 0), with rate at most 0.2 and the flatness penalty in the loss.
- `constant`: one fitted threshold per kind of probe, the same in all sessions and lists (`use_flexible_thresh` false; `thresh_ref` 2 in the settings only says that the threshold is in csim units). In Simulation 4 w2v it is `thresh_ref` 2 without a start value, because the criteria shift needs the flexible form; the base threshold is constant.
- `noise-fixed`, `noise-crit`, `noise-csim`: the noise SD is constant, or proportional to the criterion or to the csim (`thresh_noise` 0, 1, 2).
- `pos16`: Simulation 3 fitted and scored after the first 16 session positions. Since 2026-12-28 the objective and `simu3.py` do this for every run, so a new run of the script on an older fit gives another error than its saved `stats.json`.
- `prev-probe`: the search loss also has the squared error of the previous-probe effect (FAR after an old probe minus FAR after a new probe). Since 2026-12-28 this term is in the objective and in the error of `simu2.py` (not for `listref`). The `stats.json` files from before do not include it. Since 2026-12-29 the target is 0 (`prev-probe0`), not the human effect (+.055), because the human effect is response repetition.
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

Cued recall has a constant filter threshold in csim units (`c_thresh_rec`) and no threshold noise. Since 2026-12-29 `c_thresh_rec` is not a PSO parameter: the objective runs the model once and finds the best value from the saved csims, and `export_params.py` adds it to `params.json`. On the same day the noise of the accumulator changed to numpy's generator, so a rerun of a cued-recall simulation differs from an older result as with another seed. These runs use the older fitted parameters, without a refit:

| Simulation | Run | `c_thresh_rec` | Error |
|---|---|---|---|
| 5 | `5_261228_v1_constant` | .041, as fitted | .498 |
| 6a | `6a_261228_v1_constant` | .568, as fitted | .0072 |
| 6b | `6b_261228_v1_constant` | .45, set by hand (the fitted .647 was a ratio to the running mean) | .0068 |

These runs are PSO fits under the present rules (200 particles, 200 iterations). The PSO keeps the luckiest seed, so the error with other seeds is higher:

| Simulation | Run | `c_thresh_rec` | Error | Error with other seeds |
|---|---|---|---|---|
| 7 | `7_261229_v1_constant_tests1-8` | .77 | .059 | .07-.10 |
| 8 | `8_261229_v1_constant` | .40 | 3.53 | 5.1-5.4 |
| S1 | `S1_261229_v1_constant_noise-csim` | .82 | 150.4 | 156 |

`tests1-8`: the human targets of Simulation 7 leave out the retests (tests 9-12). In S1 the recall and Yule's Q fit, but the recognition rates do not.

## Scripts

- `common.py`: arguments, parameter loading, cached model runs and plot helpers.
- `simu1.py`: Simulation 1 (continuous item recognition, Experiment 1).
- `simu2.py`: Simulation 2 (continuous item recognition, Schwartz design): ROC and zROC of adjacent and remote items.
- `simu2b.py`: Simulation 2b (associative recognition, Osth design).
- `simu3.py`: Simulation 3 (item and associative continuous recognition, Hockley design): HR, FAR and d' by lag, penalties of the objective.
- `simu4.py`: Simulation 4 (item recognition, word-frequency effect; the version with criteria shift and elevated attention). It also checks runs of `4lsa` (LSA matrix, elevated attention, no criteria shift), whose names start with `4lsa` and whose folders are in `simu4lsa/`.
- `simu5.py`: Simulation 5 (cued recall by lag, Murdock design).
- `simu6a.py`: Simulation 6a (forward and backward cued recall by lag, Kahana design).
- `simu6b.py`: Simulation 6b (successive cued recall in the same or the reversed direction): joint results of the two tests and Yule's Q.
- `simu7.py`: Simulation 7 (cued recall with intrusions, Davis design): response types, intrusions by lag, responses by quarter of the test.
- `simu8.py`: Simulation 8 (cued recall with similar faces, Pantelis Experiment 1): P(correct) by similar faces, intrusions by face distance, responses by quarter of the test.
- `simuS1.py`: Simulation S1 (recognition, then cued recall, three groups): P(recall), HR, FAR and Yule's Q. `diagnostics.png` shows recognition and `diagnostics_recall.png` shows recall.
- `simuS2.py`: Simulation S2 (successive recognition, item and pair tests): yes rates of Test 1 and Test 2 and Yule's Q by condition.
- `cr_position_gt.py`: human P(correct) and P(intrusion) by quarter of the cued-recall test for Simulations 7 and 8. It writes `cr_position_gt.json`, which the fitting objective reads.

Model rates are computed from `p_yes`, the probability of a "yes" over the threshold noise, as in the fitting objective. A cached `result.parquet` without `p_yes` (made by an older model version) is run again automatically.
