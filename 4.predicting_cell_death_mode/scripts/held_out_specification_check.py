"""Do the held-out compound calls survive changing the model's class set?

held_out_stability refits once per training well left out and reports how
often the top class stays top. UM5856 reads pyroptosis in 100% of those
refits, which I reported as the call being robust.

It is not. That measure varies ONE thing, which well trains the model, and
a call can be perfectly stable to dropping wells while depending entirely
on something it never varies: which classes the model may choose from.

This script refits with the control class removed, so the model must choose
between pyroptosis and apoptosis. The three-class call on UM5856 at 10 uM
reverses, from pyroptosis in 100% of refits to apoptosis in 100% of them.

Which model is right is a separate question, and the three-class one is
probably the better fit for held-out compounds, since control is a real
possibility for several of them and this script's forced binary choice
assigns pyroptosis to compounds that are plainly quiet. The point is
narrower and survives that: a call that reverses under a defensible
alternative specification cannot be described as robust on the strength of
leave-one-well-out agreement alone.

Run:
    python 4.predicting_cell_death_mode/scripts/held_out_specification_check.py
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path("/home/lippincm/4TB_A/pyroptosis_live-cell_timelapse_analysis")
sys.path.insert(0, str(ROOT)); sys.path.insert(0, str(ROOT/"4.predicting_cell_death_mode"/"scripts"))
from train_death_mode import build_model, held_out_stability, predict_held_out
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
times = sorted(wl.Metadata_Time.unique())[::24]
wl = wl.loc[wl.Metadata_Time.isin(times)]
sets = feature_sets(config, feats)

lab2 = wl.loc[wl["Metadata_death_mode"].isin(["pyroptosis","apoptosis"])]
held  = wl.loc[wl["Metadata_death_mode"].isna()]
print(f"trained on {lab2.Metadata_Well.nunique()} wells (pyroptosis + apoptosis only)")
print("Forced 2-way call: no control class to retreat to.\n")
for name in ["hci","single_marker"]:
    st = held_out_stability(lab2, held, sets[name], "Metadata_death_mode", 0)
    print(f"=== {name} ===")
    print(f"  {'compound':<24}{'call':<12}{'agree':>7}{'p range':>14}")
    for t,r in st.iterrows():
        flag = "" if r['agreement']>=0.9 else "  UNSTABLE"
        print(f"  {t:<24}{r['call']:<12}{r['agreement']:>6.0%}  {r['p_min']:.2f}-{r['p_max']:.2f}{flag}")
    print()
