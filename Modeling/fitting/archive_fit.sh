#!/bin/bash
#SBATCH -p normal
#SBATCH -t 0-01:00
#SBATCH -c 1
#SBATCH --mem=2G
#SBATCH -o slurm-archive-%j.out
#
# Archives one finished run: packs runs/<run_name> (on $SCRATCH) with
# pack_fit.sh, copies it to past_fits/<run_name>, checks the copy, then
# deletes the scratch copy. Run it in a job: `sbatch archive_fit.sh <run_name>`
# from this folder, or directly inside an sh_dev session.
#
#   archive_fit.sh <run_name>

set -euo pipefail

# This folder; under sbatch the script runs from a spool copy, so use the submit folder
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
[ -f "$SCRIPT_DIR/pack_fit.sh" ] || SCRIPT_DIR="${SLURM_SUBMIT_DIR:-}"
[ -f "$SCRIPT_DIR/pack_fit.sh" ] || { echo "Run or submit this from Modeling/fitting/."; exit 1; }

[ $# -eq 1 ] || { echo "Usage: $0 <run_name>"; exit 1; }
NAME="$1"
SRC="$(readlink -f "$SCRIPT_DIR/runs")/$NAME"
DEST="$SCRIPT_DIR/past_fits/$NAME"
[ -d "$SRC" ] || { echo "No run folder $SRC"; exit 1; }
[ -e "$DEST" ] && { echo "$DEST already exists."; exit 1; }

# Refuse while the array job of the run is still queued or running
if [ -f "$SRC/jobs.txt" ]; then
    JOB=$(sed -n 's/^array=//p' "$SRC/jobs.txt")
    if [ -n "$JOB" ] && [ "$(squeue -h -j "$JOB" 2>/dev/null | grep -c .)" -gt 0 ]; then
        echo "Job $JOB of $NAME is still in the queue; scancel it or wait."; exit 1
    fi
fi

# Pack, copy, check the copy, then remove the scratch copy
"$SCRIPT_DIR/pack_fit.sh" "$SRC"
mkdir -p "$SCRIPT_DIR/past_fits"
rm -rf "$DEST.part"
cp -r --preserve=timestamps "$SRC" "$DEST.part"
chmod -R go+rX "$DEST.part"
if ! diff <(cd "$SRC" && find . -type f -printf '%P %s\n' | sort) <(cd "$DEST.part" && find . -type f -printf '%P %s\n' | sort) > /dev/null; then
    echo "Copy in $DEST.part does not match $SRC; scratch copy kept."; exit 1
fi
mv "$DEST.part" "$DEST"
rm -rf "$SRC"
echo "Archived $NAME to past_fits/$NAME"
