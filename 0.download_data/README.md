# Module 0: data and the train/test split

## Get the data

```bash
bash download_data.sh --dry-run              # list what would be copied
bash download_data.sh                        # bandicoot fallback path
bash download_data.sh /path/to/processed_data
DATA_SOURCE_PATH=/path bash download_data.sh
```

`--dry-run` is worth running first: it names every file and its size without
copying 1.3 GB, and it is the only way to check the source before committing
to the transfer.

The script counts the files the source offers before copying and counts them
again afterwards, failing if the two disagree. Without that, an include
pattern that matches nothing makes rsync exit 0 having copied nothing, and
the script would report success over an empty data directory.

Copies `12.aggregate_profiles/plate_*/aggregate_profiles_*.parquet` (about
1.3 GB) into `data/` at the repository root. `data/` is not tracked by git.

The `consensus_profiles_*.parquet` files are skipped: on bandicoot they are
byte-identical to the aggregate files, so copying them wastes space. This
was **checked with `cmp`**, not inferred from their equal sizes, for both
the normalized and the feature-selected pair. It is a fact about this
source directory today, so re-check it if the upstream pipeline changes
what consensus means.

Single-cell stages 10 and 11 (about 500 GB) are not copied, because the
analysis is well level.

## Build the split

```bash
python scripts/make_split.py --seed 0
```

Writes `config/well_split.json`, which every module reads.

The split is by WELL, never by row: rows of one well at neighbouring
timepoints are nearly identical, so a row-wise split would let a model
memorize a well.

| Part | Wells | What it is |
| --- | --- | --- |
| train | 11 | DMSO, nigericin + LPS, staurosporine |
| test | 5 | one well per labelled treatment |
| held out | 24 | UM5856 arms, flagellin, thapsigargin |

This is a FIRST PASS, meant to be changed. Held-out treatments are those
whose death mode is uncertain, or that are the compound under study: giving
UM5856 a label would assume the answer the analysis is meant to produce.
Edit `utils/labels.py` to relabel, then re-run.
