"""Export the best-fit parameters of a PSO run to its simulation's Analysis data folder as <run_name>.json."""

import argparse
import json
import sys
import numpy as np
from pathlib import Path
from CMR_IA.fitting import make_boundary
from simu_data import SIMU_DATA, data_dir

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

    # Save to the Analysis data folder
    out_path = data_dir(simu) / f"{args.run_name}.json"
    out_path.write_text(json.dumps(params, indent=2))
    print(f"Saved {len(params)} parameters to {out_path}")
