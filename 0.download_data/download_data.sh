#!/bin/bash
# Copy the aggregate (well-FOV-timepoint level) profiles into this repo's data/ directory.
#
# Usage:
#   bash download_data.sh                 # use DATA_SOURCE_PATH below, else the bandicoot fallback
#   bash download_data.sh /path/to/data   # use the given source path
#   DATA_SOURCE_PATH=/path bash download_data.sh
#   bash download_data.sh --dry-run       # list what WOULD be copied, copy nothing
#
# The source path must hold the processed_data stage directories
# (it must contain 12.aggregate_profiles/).
#
# Only the aggregate_profiles_*.parquet files are copied (about 1.3 GB).
# The consensus_profiles_*.parquet files are skipped: on bandicoot they are
# byte-identical copies of the aggregate files.
# Single-cell stages (10, 11) are not copied for now; analysis is well level.

set -euo pipefail

DRY_RUN=0
if [ "${1:-}" = "--dry-run" ]; then
    DRY_RUN=1
    shift
fi

# Path that houses the data. Leave blank to use the bandicoot fallback.
DATA_SOURCE_PATH="${1:-${DATA_SOURCE_PATH:-}}"

if ! command -v rsync >/dev/null 2>&1; then
    echo "Error: rsync is not installed." >&2
    exit 1
fi

BANDICOOT_DATA_PATH="/home/lippincm/mnt/bandicoot/live_cell_timelapse_pyroptosis_project_data/processed_data"

if [ -z "$DATA_SOURCE_PATH" ]; then
    echo "No data source path given. Using bandicoot: $BANDICOOT_DATA_PATH"
    DATA_SOURCE_PATH="$BANDICOOT_DATA_PATH"
fi

if [ ! -d "$DATA_SOURCE_PATH" ]; then
    echo "Error: data source path does not exist: $DATA_SOURCE_PATH" >&2
    echo "Mount bandicoot or pass a valid path." >&2
    exit 1
fi

script_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DATA_DEST_PATH="$(cd "$script_dir/.." && pwd)/data"
mkdir -p "$DATA_DEST_PATH"

DATA_DIRS=(
    "12.aggregate_profiles"
)

for data_dir in "${DATA_DIRS[@]}"; do
    if [ ! -d "$DATA_SOURCE_PATH/$data_dir" ]; then
        echo "Error: missing $data_dir in $DATA_SOURCE_PATH" >&2
        exit 1
    fi
    # Count what the source actually offers. Without this, a pattern that
    # matches nothing makes rsync succeed having copied no files, and the
    # script would report success over an empty data directory.
    available=$(find "$DATA_SOURCE_PATH/$data_dir" -name "aggregate_profiles_*.parquet" | wc -l)
    if [ "$available" -eq 0 ]; then
        echo "Error: no aggregate_profiles_*.parquet under $DATA_SOURCE_PATH/$data_dir" >&2
        echo "The source has the directory but not the files this expects." >&2
        exit 1
    fi
    echo "Found $available aggregate profile file(s) in $data_dir"

    if [ "$DRY_RUN" -eq 1 ]; then
        echo "Dry run, copying nothing. These would be copied:"
        find "$DATA_SOURCE_PATH/$data_dir" -name "aggregate_profiles_*.parquet" \
            -printf "  %p (%s bytes)\n"
        continue
    fi

    echo "Copying aggregate profiles from $data_dir ..."
    # keep the directory tree (plate_*/), copy only aggregate_profiles_*.parquet
    rsync -ah --info=progress2 --prune-empty-dirs \
        --include "*/" \
        --include "aggregate_profiles_*.parquet" \
        --exclude "*" \
        "$DATA_SOURCE_PATH/$data_dir/" "$DATA_DEST_PATH/$data_dir/"

    # Confirm the copy landed, rather than trusting rsync's exit code.
    copied=$(find "$DATA_DEST_PATH/$data_dir" -name "aggregate_profiles_*.parquet" | wc -l)
    if [ "$copied" -ne "$available" ]; then
        echo "Error: copied $copied file(s) but the source has $available." >&2
        exit 1
    fi
    echo "Verified $copied of $available file(s) in place."
done

if [ "$DRY_RUN" -eq 1 ]; then
    echo "Dry run complete. Nothing was copied."
else
    echo "Data copied to $DATA_DEST_PATH"
fi
