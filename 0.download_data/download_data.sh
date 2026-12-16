#!/bin/bash
# Copy the aggregate (well-FOV-timepoint level) profiles into this repo's data/ directory.
#
# Usage:
#   bash download_data.sh                 # use DATA_SOURCE_PATH below, else the bandicoot fallback
#   bash download_data.sh /path/to/data   # use the given source path
#   DATA_SOURCE_PATH=/path bash download_data.sh
#
# The source path must hold the processed_data stage directories
# (it must contain 12.aggregate_profiles/).
#
# Only the aggregate_profiles_*.parquet files are copied (about 1.3 GB).
# The consensus_profiles_*.parquet files are skipped: on bandicoot they are
# byte-identical copies of the aggregate files.
# Single-cell stages (10, 11) are not copied for now; analysis is well level.

set -euo pipefail

# Path that houses the data. Leave blank to use the bandicoot fallback.
DATA_SOURCE_PATH="${1:-${DATA_SOURCE_PATH:-}}"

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
    echo "Copying aggregate profiles from $data_dir ..."
    # keep the directory tree (plate_*/), copy only aggregate_profiles_*.parquet
    rsync -ah --info=progress2 --prune-empty-dirs \
        --include "*/" \
        --include "aggregate_profiles_*.parquet" \
        --exclude "*" \
        "$DATA_SOURCE_PATH/$data_dir/" "$DATA_DEST_PATH/$data_dir/"
done

echo "Data copied to $DATA_DEST_PATH"
