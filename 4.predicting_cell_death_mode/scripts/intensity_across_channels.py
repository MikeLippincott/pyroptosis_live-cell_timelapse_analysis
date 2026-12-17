"""The matched comparison: Intensity features, every channel, same count.

The control for feature_family_contribution.py. CL640 Intensity wins with
39 features, which could mean the channel matters or could mean small
feature sets face a lower grouping floor. Holding the family fixed and
varying only the channel separates the two. See that script's docstring for
the numbers and the multiplicity accounting.

Run:
    python 4.predicting_cell_death_mode/scripts/intensity_across_channels.py
"""
import sys
from pathlib import Path
import numpy as np
ROOT = Path("/home/lippincm/4TB_A/pyroptosis_live-cell_timelapse_analysis")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"4.predicting_cell_death_mode"/"scripts"))
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score
from scipy import stats
from train_death_mode import build_model
from test_plate_position import shuffle_labels_by_block
from utils.config import load_config
from utils.data_loading import (TREATMENT_COLUMNS, aggregate_fovs, drop_degenerate_features,
    feature_columns, list_columns, load_profiles)
from utils.labels import add_treatment_columns

config = load_config()
cols = list_columns(config, "normalized"); feats = feature_columns(cols)
meta = [c for c in TREATMENT_COLUMNS if c in cols]
f = add_treatment_columns(load_profiles(config, profile="normalized", columns=feats+meta, apply_window=True))
f, feats = drop_degenerate_features(f, feats)
wl = add_treatment_columns(aggregate_fovs(f, feats))

FAMILIES = {}
for ch in ["CL488","CL640","NucleoLive","SYTOX"]:
    FAMILIES[f"{ch} Intensity"] = [
        c for c in feats if ch in c and c.split("_")[1] == "Intensity"]
FAMILIES["all four Intensity"] = sorted(
    {c for v in FAMILIES.values() for c in v})

def score(fr, fl):
    X=fr[fl].to_numpy(float); y=fr["Metadata_death_mode"].to_numpy(); g=fr["Metadata_Well"].to_numpy()
    p=np.empty_like(y)
    for a,b in LeaveOneGroupOut().split(X,y,g):
        m=build_model(0); m.fit(X[a],y[a]); p[b]=m.predict(X[b])
    return float(balanced_accuracy_score(y,p))

lab = wl.loc[wl["Metadata_death_mode"].isin(["pyroptosis","control"])]
times=[t for t in sorted(lab.Metadata_Time.unique()) if t<=69][::4]
print(f"pyroptosis vs control, clean window 1-69, {len(times)} timepoints\n")
print(f"  {'family':<22}{'n':>5}{'acc':>8}{'floor':>8}{'gain':>8}{'>0 at':>7}{'p':>8}")
for name, fl in FAMILIES.items():
    g=[];accs=[]
    for t in times:
        at=lab.loc[lab.Metadata_Time==t]
        sh=[shuffle_labels_by_block(at,100+r) for r in range(3)]
        a=score(at,fl); accs.append(a); g.append(a-float(np.mean([score(s,fl) for s in sh])))
    g=np.array(g); p=stats.wilcoxon(g,alternative="greater").pvalue
    print(f"  {name:<22}{len(fl):>5}{np.mean(accs):>8.3f}{np.mean(accs)-g.mean():>8.3f}{g.mean():>+8.3f}{(g>0).mean():>6.0%}{p:>8.3f}")

