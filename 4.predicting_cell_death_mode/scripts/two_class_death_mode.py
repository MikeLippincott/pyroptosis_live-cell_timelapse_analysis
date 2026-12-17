"""Pyroptosis against apoptosis only, where the plate confound is symmetric.

Why this exists. The three-class result includes the control class, and DMSO
is the only condition whose wells are scattered across the plate rather than
placed in an adjacent block. per_class_recall.py shows what that does: the
blocked classes are classified at 83 to 100 percent at timepoint 1, before
any drug could act, while the scattered control class sits at 0.375.

That asymmetry also reaches the grouping floor, because the floor is
estimated by moving labels between treatments, and one of those labels
belongs to a differently-laid-out condition. So the three-class gain above
floor is measured against a floor the scattered class distorts.

Dropping control removes the asymmetry. Pyroptosis and apoptosis are both
in adjacent blocks, so plate position helps each equally and whatever it
contributes cancels in the comparison. It is also the question the
hypothesis actually asks: can a readout tell one death mode from another?

The answer changes a claim. In the three-class setup SYTOX scores BELOW its
own floor early, which reads as "SYTOX carries no death-mode information".
Here it scores above it, by less than HCI does. So the supported claim is
that SYTOX carries LESS early information than HCI, not none.

Run:
    python 4.predicting_cell_death_mode/scripts/two_class_death_mode.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/lippincm/4TB_A/pyroptosis_live-cell_timelapse_analysis")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"4.predicting_cell_death_mode"/"scripts"))
from sklearn.model_selection import LeaveOneGroupOut
from sklearn.metrics import balanced_accuracy_score
from train_death_mode import build_model
from test_plate_position import shuffle_labels_by_block
from utils.config import load_config
from utils.data_loading import (TREATMENT_COLUMNS, aggregate_fovs, drop_degenerate_features,
    feature_columns, feature_sets, list_columns, load_profiles)
from utils.labels import add_treatment_columns

config = load_config()
cols = list_columns(config, "normalized"); feats = feature_columns(cols)
meta = [c for c in TREATMENT_COLUMNS if c in cols]
f = add_treatment_columns(load_profiles(config, profile="normalized", columns=feats+meta, apply_window=True))
f, feats = drop_degenerate_features(f, feats)
wl = add_treatment_columns(aggregate_fovs(f, feats))
lab = wl.loc[wl["Metadata_death_mode"].isin(["pyroptosis","apoptosis"])]
sets = feature_sets(config, feats)
print(f"{lab.Metadata_Well.nunique()} wells, 2 classes, both in adjacent blocks")

def score(fr, fl):
    X=fr[fl].to_numpy(float); y=fr["Metadata_death_mode"].to_numpy(); g=fr["Metadata_Well"].to_numpy()
    p=np.empty_like(y)
    for a,b in LeaveOneGroupOut().split(X,y,g):
        m=build_model(0); m.fit(X[a],y[a]); p[b]=m.predict(X[b])
    return float(balanced_accuracy_score(y,p))

times = sorted(lab.Metadata_Time.unique())[::8]
rows=[]
for t in times:
    at = lab.loc[lab.Metadata_Time==t]
    shuf = [shuffle_labels_by_block(at, 100+r) for r in range(5)]
    for name in ["hci","single_marker"]:
        fl = sets[name]
        rows.append({"t":int(t),"set":name,"acc":score(at,fl),
                     "floor":float(np.mean([score(s,fl) for s in shuf]))})
d=pd.DataFrame(rows); d["gain"]=d.acc-d.floor
for w,lbl in [(d[d.t<100],"early (<100)"),(d[d.t>=100],"late (>=100)")]:
    print(f"\n{lbl}  n={w.t.nunique()} timepoints")
    for name in ["hci","single_marker"]:
        s=w[w["set"]==name]
        print(f"  {name:<16} acc {s.acc.mean():.3f}  floor {s.floor.mean():.3f}  gain {s.gain.mean():+.3f}")
from scipy import stats
e=d[d.t<100].pivot_table(index="t",columns="set",values="gain")
diff=e["hci"]-e["single_marker"]
print(f"\nearly HCI-SYTOX gain difference: {diff.mean():+.3f}, HCI larger in {(diff>0).mean():.0%}, p={stats.wilcoxon(diff,alternative='greater').pvalue:.4f}")
