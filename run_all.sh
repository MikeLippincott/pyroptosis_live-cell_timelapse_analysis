#!/bin/bash
# Reproduce the whole analysis, in order.
#
# Usage:
#   bash run_all.sh                   # run every module
#   bash run_all.sh --quick           # smoke test; OVERWRITES the results
#   bash run_all.sh --quick --force   # the same, without the confirmation
#
# Each module writes to its own results/ and figures/ directories.
# The analysis window in config/ applies to every module: change it once
# and re-run this script to retune everything.

set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"

# The cross-checks refit per timepoint, so they take the coarse step under
# --quick and a finer one otherwise.
CHECK_STEP=4
# Block shuffles averaged for each cross-check's grouping floor. At 3 the
# floor moved the gain figures by up to 0.1 between time steps, which made
# the second decimal of every reported gain meaningless.
CHECK_SHUFFLES=15
# The position check's p-value is a permutation p, so its smallest possible
# value is 1/(shuffles+1). Below 20 no result under 0.05 can be reached at
# all, however strong the effect.
POSITION_SHUFFLES=20

PYTHON=".venv/bin/python"
if [ ! -x "$PYTHON" ]; then
    echo "No virtual environment found. Run: uv sync" >&2
    exit 1
fi

# --quick trades resolution for speed, for a smoke test of the pipeline.
#
# It OVERWRITES the results with coarse ones. That is worth stating loudly:
# a smoke-resolution results file looks exactly like a full one, and a
# figure built from it looks finished. check_results.py flags it afterwards,
# but a person who runs --quick to check the plumbing should know before
# it happens, not after.
QUICK=0
if [ "${1:-}" = "--quick" ]; then
    QUICK=1
    TIME_STEP=48
    CHECK_STEP=16
    CHECK_SHUFFLES=3
    POSITION_SHUFFLES=5
    NULL_REPEATS=5
    MAP_NULL=50
    echo "=============================================="
    echo " SMOKE TEST: --quick"
    echo "=============================================="
    echo "This checks that the pipeline runs. It OVERWRITES every results"
    echo "file with a coarse version that cannot be published."
    echo "Re-run 'bash run_all.sh' with no arguments to restore them."
    echo
    if [ -t 0 ]; then
        read -r -p "Overwrite the results with a smoke run? [y/N] " reply
        case "$reply" in
            [yY]*) ;;
            *) echo "Nothing was changed."; exit 0 ;;
        esac
    elif [ "${2:-}" != "--force" ]; then
        # Nothing can answer a prompt here, so refuse rather than destroy
        # results a script or a background run did not mean to touch.
        echo "Refusing: --quick overwrites the results and nothing can"
        echo "confirm that here. Re-run as: bash run_all.sh --quick --force"
        exit 1
    fi
else
    TIME_STEP=8
    NULL_REPEATS=20
    MAP_NULL=200
fi

echo "=============================================="
echo " 0. Data and the train/test split"
echo "=============================================="
if [ ! -d data/12.aggregate_profiles ]; then
    echo "Downloading the aggregate profiles ..."
    bash 0.download_data/download_data.sh
else
    echo "data/12.aggregate_profiles is already present."
fi
"$PYTHON" 0.download_data/scripts/make_split.py

echo
echo "=============================================="
echo " 1. Photobleaching and phototoxicity"
echo "=============================================="
# No --write-window here: cutting the window changes every later module, so
# a person decides it after reading the report and the figure.
"$PYTHON" 1.assess_photobleaching_and_clean/scripts/assess_photobleaching.py
"$PYTHON" 1.assess_photobleaching_and_clean/scripts/plot_photobleaching.py

echo
echo "=============================================="
echo " 2. EDA: mAP over time"
echo "=============================================="
"$PYTHON" -W ignore 2.EDA/scripts/run_map.py \
    --time-step "$TIME_STEP" --null-size "$MAP_NULL"
"$PYTHON" 2.EDA/scripts/plot_map.py
"$PYTHON" 2.EDA/scripts/test_hci_advantage.py

echo
echo "=============================================="
echo " 3. Onset timing: SYTOX vs HCI"
echo "=============================================="
# Both metrics are run, and each keeps its own file. Before --output
# existed the second run overwrote the first, so the euclidean result was
# computed and then discarded, and only cosine was ever on disk.
"$PYTHON" -W ignore 3.compare_sytox_to_CL/scripts/onset_timing.py \
    --output 3.compare_sytox_to_CL/results/onset_timing_euclidean.parquet
echo
echo "--- the same comparison with cosine distance ---"
# Cosine keeps the canonical filename: it is what the READMEs quote.
"$PYTHON" -W ignore 3.compare_sytox_to_CL/scripts/onset_timing.py --metric cosine
echo
echo "--- cosine again, with each control left out of its own envelope ---"
"$PYTHON" -W ignore 3.compare_sytox_to_CL/scripts/onset_timing.py --metric cosine \
    --leave-one-out-envelope \
    --output 3.compare_sytox_to_CL/results/onset_timing_leave_one_out.parquet

echo
echo "=============================================="
echo " 4. Predicting the death mode"
echo "=============================================="
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/train_death_mode.py \
    --time-step "$TIME_STEP" --null-repeats "$NULL_REPEATS"
"$PYTHON" 4.predicting_cell_death_mode/scripts/plot_death_mode.py
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/death_mode_over_time.py \
    --time-step "$TIME_STEP" --null-repeats 5 \
    --block-shuffles "$CHECK_SHUFFLES"
"$PYTHON" 4.predicting_cell_death_mode/scripts/plot_death_mode_over_time.py
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/test_plate_position.py \
    --time-step "$TIME_STEP" --block-shuffles "$POSITION_SHUFFLES"

echo
echo "=============================================="
echo " Audit: do the results match the window?"
echo "=============================================="

# The checks added while chasing the result down to a channel. These PRINT
# their findings rather than writing stamped parquet, so check_results.py
# cannot audit them and the READMEs quoting their numbers are only as
# current as the last run of this script. Writing them as stamped results is
# the obvious next piece of infrastructure.
#
# Each honours the configured window; the --max-timepoint defaults narrow
# further to module 1's proposed clean window, which is where the channel
# result separates from the crowding confound.
echo
echo "--- cross-checks on the death-mode result ---"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/per_class_recall.py \
    --time-step "$CHECK_STEP"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/specification_sweep.py \
    --block-shuffles "$CHECK_SHUFFLES"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/channel_contribution.py \
    --time-step "$CHECK_STEP" --block-shuffles "$CHECK_SHUFFLES"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/intensity_across_channels.py \
    --time-step "$CHECK_STEP" --block-shuffles "$CHECK_SHUFFLES"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/feature_family_contribution.py \
    --time-step "$CHECK_STEP" --block-shuffles "$CHECK_SHUFFLES"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/intensity_direction.py
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/held_out_specification_check.py \
    --time-step "$CHECK_STEP"
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/two_class_death_mode.py \
    --time-step "$CHECK_STEP" --block-shuffles "$CHECK_SHUFFLES"
# The floor-noise measurement, which settles whether a thin grouping-floor
# estimate is biased or merely noisy. It is the slowest step in the file by
# a wide margin: 12 repeats at five shuffle counts is about 6800 leave-one-
# well-out fits. It earns the cost by being window-dependent, so a changed
# window changes its answer, and its table in the top-level README would
# otherwise quote a file nothing refreshes.
"$PYTHON" -W ignore 4.predicting_cell_death_mode/scripts/measure_floor_noise.py

"$PYTHON" -W ignore 3.compare_sytox_to_CL/scripts/reconcile_with_module4.py

# --strict so the pipeline FAILS when its own output does not pass. Without
# it this script exited 0 while leaving a stale headline, because the audit
# only printed. A green run that is not green is worse than a red one.
# "aside" files, which are deliberate alternative windows, do not count.
"$PYTHON" check_results.py --strict

echo
if [ "$QUICK" -eq 1 ]; then
    echo "SMOKE TEST COMPLETE. The results above are too coarse to publish."
    echo "Run 'bash run_all.sh' with no arguments to produce real ones."
else
    echo "Done. Figures are in each module's figures/ directory."
fi
