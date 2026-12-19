#!/bin/bash
#SBATCH -p normal
#SBATCH -t 2-00:00
#SBATCH -c 1
#SBATCH -N 1
#SBATCH --mem=5G
#SBATCH -o slurm-%A_%a.out
#
# One task of a PSO array: runs the cmr env python with all given arguments.
# Submitted by submit_fit.sh, which sets the job name, array, and log path.

umask 022

PY="$GROUP_HOME/miniforge3/envs/cmr/bin/python"

echo "$PY -u $*"
exec "$PY" -u "$@"
