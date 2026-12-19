#!/bin/bash
#
# Packs a finished fit folder in place so it has few files: removes the PSO
# claim files, and packs the per-particle *data*.pkl files into
# outfiles/data_pkl.tar.gz, and noise_files/ and slurm_out/ into .tar.gz files.
# Safe to run again on a packed folder. Used by archive_fit.sh.
#
#   pack_fit.sh <fit_dir>

set -euo pipefail

[ $# -eq 1 ] && [ -d "$1/outfiles" ] || { echo "Usage: $0 <fit_dir>  (must contain outfiles/)"; exit 1; }
cd "$1"

# Pack the files named in list $2 (relative to folder $1) into $3, check the count, then delete them
pack() {
    local base="$1" list="$2" out="$3"
    local n; n=$(grep -c . "$list" || true)
    [ "$n" -gt 0 ] || return 0
    if [ -e "$out" ]; then echo "$out exists but $n loose files remain; check by hand."; exit 1; fi
    tar czf "$out.part" -C "$base" -T "$list"
    local m; m=$(tar tzf "$out.part" | grep -vc '/$' || true)
    if [ "$m" -ne "$n" ]; then echo "$out.part has $m files, expected $n; stopping."; exit 1; fi
    mv "$out.part" "$out"
    (cd "$base" && xargs -d '\n' rm -f < "$list")
    echo "Packed $n files into $out"
}

LIST=$(mktemp "${L_SCRATCH_JOB:-${TMPDIR:-/tmp}}/pack_fit.XXXXXX")
trap 'rm -f "$LIST"' EXIT

# Drop the PSO claim files
find outfiles -maxdepth 1 -name '*tempfile*' -delete

# Per-particle stats pickles
find outfiles -maxdepth 1 -name '*data*.pkl' -printf '%f\n' > "$LIST"
pack outfiles "$LIST" outfiles/data_pkl.tar.gz

# Noise files and Slurm logs, as whole folders
for d in noise_files slurm_out; do
    [ -d "$d" ] || continue
    find "$d" -type f -printf '%p\n' > "$LIST"
    pack . "$LIST" "$d.tar.gz"
    rmdir "$d" 2>/dev/null || { echo "$d is not empty after packing; check by hand."; exit 1; }
done
