"""Run one task of a PSO fit of CMR-IA for one simulation; all tasks of a fit share one run folder."""

import argparse
import json
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from CMR_IA.fitting import make_boundary
from CMR_IA.pso import run_pso
from CMR_IA.utils import make_params, source_files, source_hash
from simu_data import SIMU_DATA, data_files, load_simu_data

# Settings that must be the same for every task of a run
FIT_KEYS = ("simu", "swarm_size", "n_iter", "seed_file", "seed_radius", "fixed", "neighbors")
REPO_DIR = Path(__file__).resolve().parents[2]
REPO_PKG = REPO_DIR / "Modeling" / "CMR_IA" / "CMR_IA"


# Command-line arguments
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("simu", choices=list(SIMU_DATA), help="simulation name")
    p.add_argument("--run-dir", required=True, help="run folder shared by all tasks of this fit")
    p.add_argument("--swarm-size", type=int, default=200, help="number of particles (default 200)")
    p.add_argument("--n-iter", type=int, default=200, help="number of PSO iterations (default 200)")
    p.add_argument("--seed-file", help="JSON of parameter values to warm-start the swarm from")
    p.add_argument("--seed-radius", type=float, default=0.1, help="half-width of the seeded region, as a fraction of each range (default 0.1)")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="fixed setting of this fit, e.g. thresh_noise=2 (repeat for more)")
    p.add_argument("--neighbors", type=int, default=0, help="ring topology: particles followed on each side; 0 is the global best (default 0)")
    p.add_argument("--prepare", action="store_true", help="only set up the run folder and noise files, do not fit")
    return p.parse_args()


# Fixed settings of this fit from KEY=VALUE strings; only parameters that exist and are not fitted
def parse_fixed(simu, pairs):
    fixed = {k: json.loads(v) for k, v in (s.split("=", 1) for s in pairs)}
    bad = [k for k in fixed if k not in make_params() or k in make_boundary(simu)[2]]
    if bad:
        sys.exit(f"--set: unknown or fitted parameters {bad}")
    return fixed or None


# Output of a git command run in the repo
def git(*args):
    return subprocess.run(["git", "-C", str(REPO_DIR), *args], capture_output=True, text=True).stdout.strip()


# Source files that differ between the installed CMR_IA and the repo copy
def changed_sources():
    inst, repo = source_files(), source_files(REPO_PKG)
    return sorted(n for n in inst.keys() | repo.keys() if n not in inst or n not in repo or inst[n].read_bytes() != repo[n].read_bytes())


# Write config.json once (atomic), or check that it matches the settings of this task and the installed code
def setup_config(run_dir, fit):
    path = run_dir / "config.json"
    if not path.exists():
        changed = changed_sources()
        if changed:
            sys.exit(f"Installed CMR_IA differs from {REPO_PKG} in {changed}. Reinstall first: "
                     "cd Modeling/CMR_IA && conda run -n cmr pip install . --no-deps --force-reinstall")
        diff = git("diff", "HEAD", "--", "Modeling/CMR_IA")
        cfg = dict(fit, created=datetime.now().isoformat(timespec="seconds"),
                   git_commit=git("rev-parse", "HEAD"), cmr_ia_dirty=bool(diff), cmr_ia_hash=source_hash())
        tmp = run_dir / f".config.{os.getpid()}.tmp"
        tmp.write_text(json.dumps(cfg, indent=2) + "\n")
        try:
            os.link(tmp, path)
            if diff:
                (run_dir / "cmr_ia.diff").write_text(diff + "\n")
        except FileExistsError:
            pass
        tmp.unlink()
    cfg = json.loads(path.read_text())
    bad = {k: (cfg.get(k), fit[k]) for k in FIT_KEYS if cfg.get(k) != fit[k]}
    if bad:
        sys.exit(f"{path} does not match the given settings (saved, given): {bad}")
    if "cmr_ia_hash" in cfg and cfg["cmr_ia_hash"] != source_hash():  # older runs have no hash
        sys.exit(f"Installed CMR_IA changed since {path} was written (CMR_IA was reinstalled during the fit).")


if __name__ == "__main__":

    # Collect the fit settings
    args = parse_args()
    run_dir = Path(args.run_dir).resolve()
    seed_file = str(Path(args.seed_file).resolve()) if args.seed_file else None
    fit = {"simu": args.simu, "swarm_size": args.swarm_size, "n_iter": args.n_iter, "seed_file": seed_file, "seed_radius": args.seed_radius, "fixed": parse_fixed(args.simu, args.set), "neighbors": args.neighbors}

    # Check the input files before any work
    missing = [str(f) for f in (*data_files(args.simu), seed_file) if f is not None and not Path(f).exists()]
    if missing:
        sys.exit(f"Missing input files: {missing}")

    # Set up the run folder
    run_dir.mkdir(parents=True, exist_ok=True)
    setup_config(run_dir, fit)
    pso_kw = {"fixed": fit["fixed"], "neighbors": args.neighbors, "swarm_size": args.swarm_size, "n_iter": args.n_iter, "seed_file": seed_file, "seed_radius_frac": args.seed_radius, "outdir": str(run_dir / "outfiles"), "noise_dir": str(run_dir / "noise_files")}

    # Write the noise files only, or load the data and run this task's share of the PSO
    if args.prepare:
        run_pso(args.simu, None, None, None, noise_only=True, **pso_kw)
    else:
        df_study, df_test, sem_mat = load_simu_data(args.simu)
        run_pso(args.simu, df_study, df_test, sem_mat, **pso_kw)
