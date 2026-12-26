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

## Scripts

- `common.py`: arguments, parameter loading, cached model runs and plot helpers.
- `simu1.py`: Simulation 1 (continuous item recognition, Experiment 1).
- `simu2.py`: Simulation 2 (continuous item recognition, Schwartz design): ROC and zROC of adjacent and remote items.
- `simu2b.py`: Simulation 2b (associative recognition, Osth design).
- `simu3.py`: Simulation 3 (item and associative continuous recognition, Hockley design): HR, FAR and d' by lag, penalties of the objective.
- `simu4.py`: Simulation 4 (item recognition, word-frequency effect; the version with criteria shift and elevated attention). It also checks runs of `4lsa` (LSA matrix, elevated attention, no criteria shift), whose names start with `4lsa` and whose folders are in `simu4lsa/`.
- `simuS2.py`: Simulation S2 (successive recognition, item and pair tests): yes rates of Test 1 and Test 2 and Yule's Q by condition.

Model rates are computed from `p_yes`, the probability of a "yes" over the threshold noise, as in the fitting objective. A cached `result.parquet` without `p_yes` (made by an older model version) is run again automatically.
