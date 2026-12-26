#!/bin/bash
#
# Submits one PSO array job per simulation. Each fit gets its own run folder
# runs/<simu>_<yymmdd>_<tag> (runs/ links to $SCRATCH),
# a completion notice (notify_done.sh) and a stall watchdog (watchdog.sh).
#
#   submit_fit.sh --tag TAG [options] SIMU [SIMU ...]
#
# Options:
#   -s N               swarm size (default 200)
#   -i N               PSO iterations (default 200)
#   -n N               array tasks per fit (default: swarm size)
#   -t TIME            time limit per task (default 2-00:00)
#   --seed FILE        warm-start JSON of parameter values (one SIMU only)
#   --seed-radius R    half-width of the seeded region, fraction of range (default 0.1)
#   --tag TAG          required; what is special about the fit, e.g. listref_win16
#   --set KEY=VALUE    fixed setting of the fit, e.g. thresh_noise=2 (repeat for more)
#   --neighbors K      ring topology, K neighbors on each side (default 0: global best)
#   --quiet            no ntfy notice and no watchdog (for tests)
#   --dry-run          print the run names and commands, change nothing
#
# Examples:
#   submit_fit.sh --tag listref S1 S2
#   submit_fit.sh --seed ../../Analysis/simuS2_recog_recog/data/simuS2_params.json --tag seeded S2
#   submit_fit.sh -s 4 -i 2 -n 2 --tag test --quiet 5 S2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="$GROUP_HOME/miniforge3/envs/cmr/bin/python"
RUNS_REAL="$SCRATCH/cmr_fits/runs"

usage() { sed -n '2,25p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 1; }

# Parse options
SWARM=200; NITER=200; NTASKS=""; TIME="2-00:00"; SEED=""; RADIUS=""; TAG=""; SETS=(); NEIGH=""; QUIET=0; DRY=0; SIMUS=()
while [ $# -gt 0 ]; do
    case "$1" in
        -s) SWARM="$2"; shift 2 ;;
        -i) NITER="$2"; shift 2 ;;
        -n) NTASKS="$2"; shift 2 ;;
        -t) TIME="$2"; shift 2 ;;
        --seed) SEED="$(readlink -f "$2")"; shift 2 ;;
        --seed-radius) RADIUS="$2"; shift 2 ;;
        --tag) TAG="$2"; shift 2 ;;
        --set) SETS+=(--set "$2"); shift 2 ;;
        --neighbors) NEIGH="$2"; shift 2 ;;
        --quiet) QUIET=1; shift ;;
        --dry-run) DRY=1; shift ;;
        -h|--help) usage ;;
        -*) echo "Unknown option: $1"; usage ;;
        *) SIMUS+=("$1"); shift ;;
    esac
done
[ ${#SIMUS[@]} -ge 1 ] || usage
[[ "$TAG" =~ ^[A-Za-z0-9._+-]+$ ]] || { echo "Give --tag TAG (letters, digits, . _ + -): what is special about this fit."; exit 1; }
NTASKS="${NTASKS:-$SWARM}"
if [ -n "$SEED" ] && [ ${#SIMUS[@]} -gt 1 ]; then
    echo "--seed applies to one simulation only; submit seeded fits one at a time."; exit 1
fi
PSO_ARGS=(--swarm-size "$SWARM" --n-iter "$NITER" ${SETS[@]+"${SETS[@]}"})
[ -n "$SEED" ] && PSO_ARGS+=(--seed-file "$SEED")
[ -n "$NEIGH" ] && PSO_ARGS+=(--neighbors "$NEIGH")
[ -n "$RADIUS" ] && PSO_ARGS+=(--seed-radius "$RADIUS")

# Link runs/ to the scratch folder for live runs
if [ "$DRY" -eq 0 ]; then
    mkdir -p "$RUNS_REAL"
    [ -e "$SCRIPT_DIR/runs" ] || ln -s "$RUNS_REAL" "$SCRIPT_DIR/runs"
fi

# Set up every run folder first, so a bad simu name or input submits nothing
DATE=$(date +%y%m%d)
NAMES=(); CREATED=()
cleanup() { for d in ${CREATED[@]+"${CREATED[@]}"}; do rm -rf "$d"; done; }
for SIMU in "${SIMUS[@]}"; do
    NAME="${SIMU}_${DATE}_${TAG}"
    RUN_DIR="$RUNS_REAL/$NAME"
    if [ -e "$RUN_DIR" ] || [ -e "$SCRIPT_DIR/past_fits/$NAME" ]; then
        echo "Run $NAME already exists; use another --tag."; cleanup; exit 1
    fi
    NAMES+=("$NAME")
    if [ "$DRY" -eq 1 ]; then
        echo "[dry-run] $PY $SCRIPT_DIR/pso_cmr.py $SIMU --run-dir $RUN_DIR ${PSO_ARGS[*]} --prepare"
        continue
    fi
    echo "Preparing $NAME ..."
    CREATED+=("$RUN_DIR")
    mkdir -p "$RUN_DIR/slurm_out"
    if ! "$PY" "$SCRIPT_DIR/pso_cmr.py" "$SIMU" --run-dir "$RUN_DIR" "${PSO_ARGS[@]}" --prepare > "$RUN_DIR/slurm_out/prepare.out" 2>&1; then
        cat "$RUN_DIR/slurm_out/prepare.out"; echo "Preparing $NAME failed; nothing was submitted."; cleanup; exit 1
    fi
done

# Submit the array (from fitting/, since obj_func reads ../../Analysis), the notice and the watchdog of each run
for k in "${!SIMUS[@]}"; do
    SIMU="${SIMUS[$k]}"; NAME="${NAMES[$k]}"; RUN_DIR="$RUNS_REAL/$NAME"
    SB=(sbatch --parsable --array=1-"$NTASKS" -t "$TIME" -J "$NAME" -D "$SCRIPT_DIR" -o "$RUN_DIR/slurm_out/%A_%a.out"
        "$SCRIPT_DIR/runpyfile.sh" "$SCRIPT_DIR/pso_cmr.py" "$SIMU" --run-dir "$RUN_DIR" "${PSO_ARGS[@]}")
    if [ "$DRY" -eq 1 ]; then echo "[dry-run] ${SB[*]}"; continue; fi
    JOB=$("${SB[@]}"); JOB="${JOB%%;*}"
    echo "$NAME: array job $JOB ($NTASKS tasks)"
    echo "array=$JOB" > "$RUN_DIR/jobs.txt"
    [ "$QUIET" -eq 1 ] && continue

    NJOB=$(sbatch --parsable --dependency=afterany:"$JOB" -J "notify_$NAME" -o "$RUN_DIR/slurm_out/notify-%j.out" \
        "$SCRIPT_DIR/notify_done.sh" "$JOB" "$NAME"); NJOB="${NJOB%%;*}"
    echo "notify=$NJOB" >> "$RUN_DIR/jobs.txt"

    # Add a watchdog scrontab entry for this run; notify_done.sh removes it when the array ends
    WD_MARKER="watchdog.sh $JOB "
    EXISTING=$(scrontab -l 2>/dev/null) || EXISTING=""
    (printf '%s\n' "$EXISTING" | awk -v marker="$WD_MARKER" '
        /^#SCRON/ { buf[n++]=$0; next }
        {
            if (index($0, marker) > 0) { n=0; next }
            for (i=0;i<n;i++) print buf[i]
            n=0
            print $0
        }
        END { for (i=0;i<n;i++) print buf[i] }
    '; cat <<EOF
#SCRON -p service
#SCRON -t 00:02:00
#SCRON -J wd_${NAME}
#SCRON -D ${RUN_DIR}
#SCRON -o ${RUN_DIR}/slurm_out/watchdog-%j.out
#SCRON --open-mode=append
#SCRON --dependency=singleton
*/2 * * * * ${SCRIPT_DIR}/watchdog.sh $JOB ${RUN_DIR}/outfiles 15
EOF
    ) | scrontab -
    echo "$NAME: notify job $NJOB, watchdog wd_$NAME"
done
