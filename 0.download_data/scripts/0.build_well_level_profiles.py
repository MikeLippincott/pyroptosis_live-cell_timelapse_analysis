#!/usr/bin/env python
# coding: utf-8

# # Build the well-level profile table
# 
# **Purpose.** Every downstream module analyses *wells*, but the aggregate profiles on the NAS hold one row per
# **well × field of view (FOV) × timepoint**. This notebook checks the file, averages the FOVs of each well, and
# writes one row per **well × timepoint** to `data/interim/`.
# 
# **Unit of analysis.** The well. FOVs are technical replicates inside a well, so they are averaged rather than
# counted as extra samples. The plate is a single experiment, so there are no biological replicates beyond the
# 4-6 wells per treatment.
# 
# **Inputs.** `aggregate_profiles_from_normalized.parquet` (copied untouched from the NAS `bandicoot` into
# `data/12.aggregate_profiles/plate_2/`, along with `aggregate_profiles_from_feature_selected.parquet`). Raw data are never modified.
# 
# **Outputs** (all in `data/interim/`, which is not tracked by Git):
# `well_level_normalized.parquet`, `well_metadata.parquet`, `feature_manifest.parquet`, `provenance.json`.

# In[ ]:


import json
import shutil
import sys
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow
from nas_path_package.core import init_notebook, nas_path_check

root_dir, in_notebook = init_notebook()
data_dir = nas_path_check(root_dir, nas_name="bandicoot")
sys.path.insert(0, str(root_dir))

from utils.profiles import (
    PROFILE_FILES,
    PROJECT_SUBPATH,
    aggregate_fov_to_well,
    describe_features,
    label_treatments,
    profile_path,
)

raw_local_dir = root_dir / "data" / "12.aggregate_profiles" / "plate_2"
raw_local_dir.mkdir(parents=True, exist_ok=True)
for kind, fname in PROFILE_FILES.items():
    nas_file = Path(data_dir) / PROJECT_SUBPATH / fname
    local_file = raw_local_dir / fname
    if nas_file.is_file() and (not local_file.is_file() or local_file.stat().st_size != nas_file.stat().st_size):
        print(f"copying {kind}: {nas_file} -> {local_file}")
        shutil.copy2(nas_file, local_file)

source = profile_path("normalized", root_dir, data_dir)
interim = root_dir / "data" / "interim"
interim.mkdir(parents=True, exist_ok=True)
print("reading:", source)


# ## 1. Inspect the source file before changing anything

# In[ ]:


fov = pd.read_parquet(source)
feature_cols = [c for c in fov.columns if not c.startswith("Metadata_")]
fov["Metadata_Time"] = fov["Metadata_Time"].astype(int)

key = ["Metadata_Well", "Metadata_FOV", "Metadata_Time"]
checks = {
    "rows": len(fov),
    "wells": fov["Metadata_Well"].nunique(),
    "fovs_per_well_max": int(fov.groupby("Metadata_Well")["Metadata_FOV"].nunique().max()),
    "timepoints": fov["Metadata_Time"].nunique(),
    "time_min": int(fov["Metadata_Time"].min()),
    "time_max": int(fov["Metadata_Time"].max()),
    "duplicate_well_fov_time_rows": int(fov.duplicated(key).sum()),
    "features": len(feature_cols),
    "non_finite_feature_values": int((~np.isfinite(fov[feature_cols].to_numpy(dtype=float))).sum()),
    "rows_with_any_non_finite": int((~np.isfinite(fov[feature_cols].to_numpy(dtype=float))).any(axis=1).sum()),
}
pd.Series(checks)


# In[ ]:


# Which well x FOV combinations are incomplete, and is any timepoint missing?
fov_counts = fov.groupby("Metadata_Well")["Metadata_FOV"].nunique()
print("wells with fewer than 4 FOVs:\n", fov_counts[fov_counts < 4].to_string())
expected = set(range(checks["time_min"], checks["time_max"] + 1))
per_well_time = fov.groupby("Metadata_Well")["Metadata_Time"].apply(lambda s: expected - set(s))
print("\nwells with missing timepoints:", {w: sorted(m) for w, m in per_well_time.items() if m} or "none")


# ## 2. Treatment metadata
# Treatment identity is the only label available (no orthogonal LDH/IL-1β assay), so classes below are
# *treatment-associated*, not confirmed death modes. Class assignment follows `ANALYSIS_PLAN.md` §3.1.

# In[ ]:


meta_cols = [c for c in fov.columns if c.startswith("Metadata_Inducer") or c.startswith("Metadata_Inhibitor")]
well_meta = label_treatments(fov[["Metadata_Well"] + meta_cols].drop_duplicates("Metadata_Well").reset_index(drop=True))
# every well must carry exactly one treatment definition
assert well_meta["Metadata_Well"].is_unique
n_defs = fov[["Metadata_Well"] + meta_cols].drop_duplicates().groupby("Metadata_Well").size()
assert (n_defs == 1).all(), "a well carries more than one treatment definition"
well_meta = well_meta.merge(fov_counts.rename("n_fov_available"), left_on="Metadata_Well", right_index=True)
cols = ["Metadata_Well", "treatment", "dose", "dose_unit", "condition", "treatment_class", "role",
        "row_letter", "plate_col", "n_fov_available"]
well_meta[cols].sort_values(["role", "treatment", "dose", "Metadata_Well"]).reset_index(drop=True)


# In[ ]:


well_meta.groupby(["role", "treatment_class", "treatment"]).agg(
    wells=("Metadata_Well", "nunique"), doses=("dose", lambda s: sorted(set(s)))
)


# ## 3. Average FOVs into wells
# Unweighted mean of the FOV-level profiles. A cell-count-weighted mean would assume the upstream aggregation
# was a mean, which the file does not record. `n_fov` and `n_cells` are kept so this step stays auditable.

# In[ ]:


wells = aggregate_fov_to_well(fov, feature_cols)
wells = wells.merge(
    well_meta[["Metadata_Well", "treatment", "dose", "dose_unit", "condition", "treatment_class", "role",
               "row_letter", "plate_col", "plate_row"]],
    on="Metadata_Well", how="left",
)
expected_rows = checks["wells"] * checks["timepoints"]
assert len(wells) == expected_rows, (len(wells), expected_rows)
assert not wells.duplicated(["Metadata_Well", "Metadata_Time"]).any()
print(f"well x timepoint rows: {len(wells):,}  (= {checks['wells']} wells x {checks['timepoints']} timepoints)")
print("n_fov per row:", wells["n_fov"].value_counts().to_dict())


# ## 4. Feature manifest
# Compartment, category and stain are read from each feature's name. Nothing is inferred from values.
# `in_hci` / `in_sytox` define the modality sets used in module 3; object-identifier features are excluded.

# In[ ]:


manifest = describe_features(feature_cols)
manifest["non_finite"] = ~np.isfinite(wells[manifest["feature"]].to_numpy(dtype=float)).all(axis=0)
print(manifest.groupby(["family", "in_hci", "in_sytox", "id_like", "non_finite"]).size().rename("features").to_string())
print("\nSYTOX features by compartment:\n", manifest.loc[manifest.in_sytox].groupby("compartment").size().to_string())
print("\nexcluded as identifiers:", manifest.loc[manifest.id_like, "feature"].tolist())
print("excluded as non-finite:", manifest.loc[manifest.non_finite, "feature"].tolist())


# In[ ]:


wells.to_parquet(interim / "well_level_normalized.parquet", index=False)

fs_source = profile_path("feature_selected", root_dir, data_dir)
fs_fov = pd.read_parquet(fs_source)
fs_fov["Metadata_Time"] = fs_fov["Metadata_Time"].astype(int)
fs_feature_cols = [c for c in fs_fov.columns if not c.startswith("Metadata_")]
fs_wells = aggregate_fov_to_well(fs_fov, fs_feature_cols).merge(
    well_meta[["Metadata_Well", "treatment", "dose", "dose_unit", "condition", "treatment_class", "role",
               "row_letter", "plate_col", "plate_row"]],
    on="Metadata_Well", how="left",
)
assert len(fs_wells) == expected_rows, (len(fs_wells), expected_rows)
fs_wells.to_parquet(interim / "well_level_feature_selected.parquet", index=False)

well_meta.to_parquet(interim / "well_metadata.parquet", index=False)
manifest.to_parquet(interim / "feature_manifest.parquet", index=False)
provenance = {
    "source_file": str(source),
    "source_size_bytes": source.stat().st_size,
    "source_checks": checks,
    "aggregation": "unweighted mean of FOV-level profiles per well and timepoint",
    "minutes_per_timepoint_nominal": 10.0,
    "versions": {"python": platform.python_version(), "pandas": pd.__version__,
                 "numpy": np.__version__, "pyarrow": pyarrow.__version__},
}
(interim / "provenance.json").write_text(json.dumps(provenance, indent=2))
print("wrote", *sorted(p.name for p in interim.iterdir()), sep="\n  ")

