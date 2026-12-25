"""Export the best-fit parameters of a PSO run to Analysis/fits/simu<simu>/<run_name>/params.json, and its fixed settings to settings.json, where the fit-check scripts read them."""

import argparse
import json
import sys
import numpy as np
from pathlib import Path
from CMR_IA.fitting import fixed_params, make_boundary
from simu_data import SIMU_DATA, ANAL_DIR

FIT_DIR = Path(__file__).resolve().parent

if __name__ == "__main__":

    # Command-line arguments
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_name", help="folder name under past_fits/ (or runs/ for a live run)")
    p.add_argument("simu", nargs="?", help="simulation name; default: from config.json, else the run-name prefix")
    args = p.parse_args()

    # Find the run folder, archived first
    run_dir = next((FIT_DIR / b / args.run_name for b in ("past_fits", "runs") if (FIT_DIR / b / args.run_name).is_dir()), None)
    if run_dir is None:
        sys.exit(f"No run {args.run_name!r} under past_fits/ or runs/")

    # Simulation name
    cfg_path = run_dir / "config.json"
    simu = args.simu or (json.loads(cfg_path.read_text())["simu"] if cfg_path.exists() else args.run_name.split("_")[0])
    if simu not in SIMU_DATA:
        sys.exit(f"Unknown simu_name: {simu!r}")

    # Load the best parameters and name them
    xoptb_path = run_dir / "outfiles" / "xoptb.txt"
    if not xoptb_path.exists():
        sys.exit(f"xoptb.txt not found at {xoptb_path}")
    xopt = np.atleast_1d(np.loadtxt(xoptb_path))
    _, _, what_to_fit = make_boundary(simu)
    if len(xopt) != len(what_to_fit):
        sys.exit(f"Parameter count mismatch: xoptb.txt has {len(xopt)} values but simu {simu!r} expects {len(what_to_fit)}")
    params = {name: float(val) for name, val in zip(what_to_fit, xopt)}

    # Save to the fit-check folder of this run, never overwriting other values
    out_path = ANAL_DIR / "fits" / f"simu{simu}" / args.run_name / "params.json"
    if out_path.exists() and json.loads(out_path.read_text()) != params:
        sys.exit(f"{out_path} exists with other values; not overwritten.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(params, indent=2) + "\n")
    print(f"Saved {len(params)} parameters to {out_path}")

    # Save the fixed settings of the run too (runs before 2026-12-25 have none in config.json)
    cfg = json.loads(cfg_path.read_text()) if cfg_path.exists() else {}
    if "fixed" in cfg:
        out_path.with_name("settings.json").write_text(json.dumps({**fixed_params(simu), **(cfg["fixed"] or {})}, indent=2) + "\n")
