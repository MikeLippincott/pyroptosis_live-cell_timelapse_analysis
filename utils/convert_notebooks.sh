#!/usr/bin/env bash
# Regenerate every scripts/<name>.py from its notebooks/<name>.ipynb.
#
# The notebook is the source of each analysis step. The script beside it is
# a build artifact that run_all.sh executes, because a shell pipeline wants
# a plain file it can pass flags to, and because a notebook's own output
# cells do not belong in a diff.
#
# Edit the notebook, run this, commit both. Editing a script directly is
# pointless: the next run of this file overwrites it. A test
# (test_every_script_matches_the_notebook_it_came_from) fails when the two
# have drifted, so a forgotten conversion is caught rather than discovered
# later as a result nobody can reproduce.
#
# Usage:
#   ./convert_notebooks.sh            # all notebooks
#   ./convert_notebooks.sh plot_map   # just the ones named
set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-.venv/bin/python}"

if [[ ! -x "$PYTHON" ]]; then
    echo "No interpreter at $PYTHON. Run: uv sync" >&2
    exit 1
fi

shopt -s nullglob
notebooks=()
for notebook in */notebooks/*.ipynb; do
    if [[ $# -gt 0 ]]; then
        name="$(basename "$notebook" .ipynb)"
        for wanted in "$@"; do
            [[ "$name" == "$wanted" ]] && notebooks+=("$notebook")
        done
    else
        notebooks+=("$notebook")
    fi
done

if [[ ${#notebooks[@]} -eq 0 ]]; then
    echo "No notebooks matched${*:+ for: $*}" >&2
    exit 1
fi

converted=0
for notebook in "${notebooks[@]}"; do
    module_dir="$(dirname "$(dirname "$notebook")")"
    name="$(basename "$notebook" .ipynb)"
    target="$module_dir/scripts/$name.py"

    mkdir -p "$module_dir/scripts"
    # --output-dir keeps the name; nbconvert decides the extension from the
    # notebook's language_info.file_extension, and writes a .txt when that
    # is missing, leaving any old script in place and looking like success.
    "$PYTHON" -m nbconvert --to script "$notebook" \
        --output-dir "$module_dir/scripts" --log-level WARN

    if [[ ! -f "$target" ]]; then
        echo "nbconvert did not write $target." >&2
        echo "Check that $notebook has language_info.file_extension set." >&2
        exit 1
    fi

    # The export carries the notebook's own trailing blank lines through.
    "$PYTHON" - "$target" <<'TRIM'
import pathlib
import sys

path = pathlib.Path(sys.argv[1])
path.write_text(path.read_text().rstrip("\n") + "\n")
TRIM

    echo "  $notebook -> $target"
    converted=$((converted + 1))
done

echo "Converted $converted notebook(s)."
