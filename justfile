# Run the analysis modules. Notebooks are the source; `convert` writes the
# scripts/ that the other recipes execute (nbconvert --to script).
#
#   just              list recipes
#   just all          convert, then run modules 0-4 in order
#   just module 2     run one module (number)
#   just convert      regenerate scripts/ from notebooks/ only
#
# Python notebooks do the analysis and save tables; R notebooks (ggplot2) only
# draw figures from those tables. Within a module scripts run in numeric
# order, so a plot notebook always follows the notebooks that feed it.
# Scripts run from their own scripts/ directory, as the notebooks do from notebooks/.
# Module 4 notebooks 1-3 are long (notebook 1 about 45 min on 32 CPUs).
#
# Override the interpreters with e.g.  just rscript=/path/to/Rscript all

set shell := ["bash", "-euo", "pipefail", "-c"]

python := ".venv/bin/python"
rscript := "Rscript"

default:
    @just --list

# Regenerate every module's scripts/ from its notebooks/ (overwrites scripts/*).
convert:
    #!/usr/bin/env bash
    set -euo pipefail
    for nb in [0-9]*/notebooks/*.ipynb; do
        mod="$(dirname "$(dirname "$nb")")"
        {{python}} -m nbconvert --to script "$nb" --output-dir "$mod/scripts" --log-level WARN
        base="$mod/scripts/$(basename "$nb" .ipynb)"
        f="$(ls "$base".py "$base".r "$base".R 2>/dev/null | head -n1 || true)"
        [[ -n "$f" ]] || { echo "nbconvert wrote no script for $nb" >&2; exit 1; }
        {{python}} -c "import pathlib,sys; p=pathlib.Path(sys.argv[1]); p.write_text(p.read_text().rstrip('\n')+'\n')" "$f"
        echo "  $nb -> $f"
    done

# Run one module's scripts in numeric order. Example: just module 2
module n: convert
    #!/usr/bin/env bash
    set -euo pipefail
    root="$PWD"
    dirs=( {{n}}.* )
    [[ -d "${dirs[0]}" ]] || { echo "no module directory starts with '{{n}}.'" >&2; exit 1; }
    mod="${dirs[0]}"
    echo "=== $mod ==="
    for s in $(ls "$mod"/scripts/* | sort -V); do
        echo "--- $s"
        case "$s" in
            *.py)   ( cd "$mod/scripts" && "$root/{{python}}" "$(basename "$s")" ) ;;
            *.r|*.R) ( cd "$mod/scripts" && {{rscript}} "$(basename "$s")" ) ;;
        esac
    done

# Run every module in order (0 prepare ... 4 predicting death mode).
all: convert
    #!/usr/bin/env bash
    set -euo pipefail
    root="$PWD"
    for mod in $(ls -d [0-9]*/ | sort -V); do
        mod="${mod%/}"
        [[ -d "$mod/scripts" ]] || continue
        echo "=== $mod ==="
        for s in $(ls "$mod"/scripts/* | sort -V); do
            echo "--- $s"
            case "$s" in
                *.py)   ( cd "$mod/scripts" && "$root/{{python}}" "$(basename "$s")" ) ;;
                *.r|*.R) ( cd "$mod/scripts" && {{rscript}} "$(basename "$s")" ) ;;
            esac
        done
    done

# Lint the shared helpers.
lint:
    {{python}} -m ruff check utils || true
