"""Tests for the shared infrastructure in utils/.

Run:
    .venv/bin/python -m pytest tests -q
"""

from __future__ import annotations

import pandas as pd
import pytest

from utils.config import AnalysisWindow
from utils.data_loading import (
    aggregate_fovs,
    channel_of,
    feature_columns,
    feature_sets,
    group_features_by_channel,
    restrict_to_window,
)
from utils.labels import CONTROL, add_treatment_columns, treatment_name
from utils.splits import WellSplit, add_split_column, make_well_split


# -- analysis window ----------------------------------------------------


def test_window_rejects_reversed_range():
    with pytest.raises(ValueError, match="before"):
        AnalysisWindow(start_timepoint=50, end_timepoint=10)


def test_window_rejects_zero_start():
    with pytest.raises(ValueError, match="1 or more"):
        AnalysisWindow(start_timepoint=0, end_timepoint=10)


def test_window_counts_timepoints_inclusively():
    assert AnalysisWindow(5, 10).n_timepoints == 6


def test_restrict_to_window_keeps_only_the_window():
    frame = pd.DataFrame({"Metadata_Time": [1, 5, 10, 20]})
    out = restrict_to_window(frame, AnalysisWindow(5, 10))
    assert out["Metadata_Time"].tolist() == [5, 10]


def test_restrict_to_window_raises_when_nothing_is_left():
    frame = pd.DataFrame({"Metadata_Time": [1, 2, 3]})
    with pytest.raises(ValueError, match="removed every row"):
        restrict_to_window(frame, AnalysisWindow(100, 200))


# -- feature grouping ---------------------------------------------------


def test_channel_of_finds_the_channel():
    assert channel_of("Cells_Intensity_MeanIntensity_CL488") == "CL488"
    assert channel_of("Nuclei_Granularity_3_SYTOXGreen") == "SYTOXGreen"


def test_channel_of_returns_none_for_shape_features():
    assert channel_of("Nuclei_AreaShape_Area") is None


def test_channel_of_rejects_an_ambiguous_feature():
    with pytest.raises(ValueError, match="several channels"):
        channel_of("Cells_Correlation_CL488_SYTOXGreen")


def test_feature_columns_drops_metadata():
    columns = ["Metadata_Well", "Cells_AreaShape_Area"]
    assert feature_columns(columns) == ["Cells_AreaShape_Area"]


def test_group_features_by_channel_covers_every_feature():
    features = [
        "Cells_Intensity_MeanIntensity_CL488",
        "Nuclei_Granularity_3_SYTOXGreen",
        "Nuclei_AreaShape_Area",
    ]
    groups = group_features_by_channel(features)
    assert groups["CL488"] == ["Cells_Intensity_MeanIntensity_CL488"]
    assert groups["shape"] == ["Nuclei_AreaShape_Area"]
    assert sum(len(v) for v in groups.values()) == len(features)


def test_feature_sets_separates_hci_from_the_single_marker():
    class FakeConfig:
        hci_channels = ["CL488", "CL640", "NucleoLive"]
        single_marker_channels = ["SYTOXGreen"]

    features = [
        "Cells_Intensity_MeanIntensity_CL488",
        "Nuclei_Granularity_3_SYTOXGreen",
        "Nuclei_AreaShape_Area",
    ]
    sets = feature_sets(FakeConfig(), features)
    assert sets["hci"] == ["Cells_Intensity_MeanIntensity_CL488"]
    assert sets["single_marker"] == ["Nuclei_Granularity_3_SYTOXGreen"]
    assert sets["shape"] == ["Nuclei_AreaShape_Area"]
    assert len(sets["all"]) == 3
    # The combined set must not double count or drop a feature.
    assert len(sets["hci_and_single_marker"]) == 2


# -- FOV aggregation ----------------------------------------------------


def _fov_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Metadata_Well": ["B2"] * 4 + ["C2"] * 2,
            "Metadata_FOV": ["1", "2", "3", "4", "1", "2"],
            "Metadata_Time": [1, 1, 1, 1, 1, 1],
            "Metadata_Inducer1": ["DMSO"] * 4 + ["UM5856"] * 2,
            "feature": [1.0, 2.0, 3.0, 4.0, 10.0, 20.0],
        }
    )


def test_aggregate_fovs_makes_one_row_per_well_and_timepoint():
    out = aggregate_fovs(_fov_frame(), ["feature"])
    assert len(out) == 2
    assert set(out["Metadata_Well"]) == {"B2", "C2"}


def test_aggregate_fovs_records_how_many_fovs_contributed():
    out = aggregate_fovs(_fov_frame(), ["feature"]).set_index("Metadata_Well")
    # C2 has only 2 FOVs here, which is how the missing C3 FOV 1 shows up.
    assert out.loc["B2", "Metadata_n_fov"] == 4
    assert out.loc["C2", "Metadata_n_fov"] == 2


def test_aggregate_fovs_keeps_the_treatment_metadata():
    out = aggregate_fovs(_fov_frame(), ["feature"]).set_index("Metadata_Well")
    assert out.loc["B2", "Metadata_Inducer1"] == "DMSO"


def test_aggregate_fovs_rejects_an_unknown_method():
    with pytest.raises(ValueError, match="median"):
        aggregate_fovs(_fov_frame(), ["feature"], method="sum")


# -- labels -------------------------------------------------------------


def _treatment_row(**kwargs) -> pd.Series:
    base = {
        "Metadata_Inducer1": "DMSO",
        "Metadata_Inducer1_dose": 0.15,
        "Metadata_Inducer2": "DMSO",
        "Metadata_Inducer2_dose": 0.15,
        "Metadata_Inhibitor": "DMSO",
        "Metadata_Inhibitor_dose": 0.15,
    }
    base.update(kwargs)
    return pd.Series(base)


def test_treatment_name_of_an_all_dmso_well_is_the_control():
    assert treatment_name(_treatment_row()) == "DMSO"


def test_treatment_name_joins_an_inducer_pair():
    row = _treatment_row(
        Metadata_Inducer1="Nigericin",
        Metadata_Inducer1_dose=5.0,
        Metadata_Inducer2="LPS",
        Metadata_Inducer2_dose=1.0,
    )
    assert treatment_name(row) == "Nigericin_5+LPS_1"


def test_treatment_name_includes_the_inhibitor():
    row = _treatment_row(
        Metadata_Inducer1="UM5856",
        Metadata_Inducer1_dose=10.0,
        Metadata_Inhibitor="MCC950",
        Metadata_Inhibitor_dose=10.0,
    )
    assert treatment_name(row) == "UM5856_10+MCC950_10"


def test_treatment_name_keeps_a_fractional_dose():
    row = _treatment_row(
        Metadata_Inducer1="Staurosporin", Metadata_Inducer1_dose=0.1
    )
    assert treatment_name(row) == "Staurosporin_0.1"


def _labelled_frame() -> pd.DataFrame:
    rows = [
        _treatment_row(),
        _treatment_row(
            Metadata_Inducer1="Staurosporin", Metadata_Inducer1_dose=1.0
        ),
        _treatment_row(Metadata_Inducer1="UM5856", Metadata_Inducer1_dose=10.0),
    ]
    frame = pd.DataFrame(rows)
    frame["Metadata_Well"] = ["B2", "I2", "C2"]
    return frame


def test_add_treatment_columns_labels_only_the_confident_treatments():
    out = add_treatment_columns(_labelled_frame()).set_index("Metadata_Well")
    assert out.loc["B2", "Metadata_death_mode"] == CONTROL
    assert out.loc["I2", "Metadata_death_mode"] == "apoptosis"
    # UM5856 is the compound under study, so it carries no training label.
    assert pd.isna(out.loc["C2", "Metadata_death_mode"])


def test_add_treatment_columns_rejects_an_unlisted_treatment():
    frame = _labelled_frame()
    frame.loc[0, "Metadata_Inducer1"] = "SomeNewDrug"
    with pytest.raises(ValueError, match="DEATH_MODE_LABELS"):
        add_treatment_columns(frame)


# -- splits -------------------------------------------------------------


def _split_frame() -> pd.DataFrame:
    """Three wells per labelled treatment, plus a held-out treatment."""
    records = []
    plan = [
        ("DMSO", {}, ["B2", "F4", "M3"]),
        (
            "Staurosporin_1",
            {"Metadata_Inducer1": "Staurosporin", "Metadata_Inducer1_dose": 1.0},
            ["I2", "J2", "K2"],
        ),
        (
            "Nigericin_5+LPS_1",
            {
                "Metadata_Inducer1": "Nigericin",
                "Metadata_Inducer1_dose": 5.0,
                "Metadata_Inducer2": "LPS",
                "Metadata_Inducer2_dose": 1.0,
            },
            ["G3", "H3", "I3"],
        ),
        (
            "UM5856_10",
            {"Metadata_Inducer1": "UM5856", "Metadata_Inducer1_dose": 10.0},
            ["C2", "D2", "E2"],
        ),
    ]
    for _, overrides, wells in plan:
        for well in wells:
            row = _treatment_row(**overrides).to_dict()
            row["Metadata_Well"] = well
            records.append(row)
    return add_treatment_columns(pd.DataFrame(records))


def test_make_well_split_holds_back_one_well_per_labelled_treatment():
    split = make_well_split(_split_frame(), seed=0)
    # 3 labelled treatments, one test well each.
    assert len(split.test) == 3
    assert len(split.train) == 6


def test_make_well_split_holds_out_the_compound_under_study():
    split = make_well_split(_split_frame(), seed=0)
    assert set(split.held_out) == {"C2", "D2", "E2"}


def test_make_well_split_never_puts_a_well_in_two_parts():
    split = make_well_split(_split_frame(), seed=0)
    parts = split.train + split.test + split.held_out
    assert len(parts) == len(set(parts)) == 12


def test_make_well_split_is_reproducible_for_a_seed():
    first = make_well_split(_split_frame(), seed=7)
    second = make_well_split(_split_frame(), seed=7)
    assert first.test == second.test


def test_make_well_split_rejects_too_few_wells_to_test():
    with pytest.raises(ValueError, match="too few"):
        make_well_split(_split_frame(), seed=0, test_wells_per_treatment=3)


def test_make_well_split_requires_the_label_columns():
    with pytest.raises(ValueError, match="add_treatment_columns"):
        make_well_split(pd.DataFrame({"Metadata_Well": ["B2"]}))


def test_split_round_trips_through_json(tmp_path):
    split = make_well_split(_split_frame(), seed=3)
    path = split.to_json(tmp_path / "split.json")
    assert WellSplit.from_json(path).test == split.test


def test_add_split_column_rejects_an_unassigned_well():
    split = WellSplit(train=["B2"], test=["I2"], held_out=[])
    frame = pd.DataFrame({"Metadata_Well": ["B2", "I2", "ZZ99"]})
    with pytest.raises(ValueError, match="ZZ99"):
        add_split_column(frame, split)


def test_add_split_column_labels_every_row():
    split = WellSplit(train=["B2"], test=["I2"], held_out=["C2"])
    frame = pd.DataFrame({"Metadata_Well": ["B2", "I2", "C2"]})
    out = add_split_column(frame, split)
    assert out["Metadata_split"].tolist() == ["train", "test", "held_out"]


# -- module 1: control drift onset --------------------------------------


def test_find_drift_onset_returns_none_for_a_flat_trace():
    import numpy as np

    from importlib import import_module
    import sys
    from pathlib import Path

    sys.path.insert(
        0,
        str(Path(__file__).resolve().parents[1] / "1.assess_photobleaching_and_clean" / "scripts"),
    )
    module = import_module("assess_photobleaching")

    rng = np.random.default_rng(0)
    timepoints = np.arange(1, 201)
    values = rng.normal(0, 0.01, size=200)
    assert module.find_drift_onset(timepoints, values) is None


def test_find_drift_onset_finds_a_sustained_departure():
    import numpy as np
    from importlib import import_module

    module = import_module("assess_photobleaching")

    rng = np.random.default_rng(0)
    timepoints = np.arange(1, 201)
    values = rng.normal(0, 0.01, size=200)
    values[120:] += 5.0  # a large, sustained shift
    onset = module.find_drift_onset(timepoints, values)
    assert onset is not None
    assert 118 <= onset <= 124


def test_find_drift_onset_ignores_a_single_spike():
    import numpy as np
    from importlib import import_module

    module = import_module("assess_photobleaching")

    rng = np.random.default_rng(0)
    timepoints = np.arange(1, 201)
    values = rng.normal(0, 0.01, size=200)
    values[150] += 5.0  # one noisy frame only
    assert module.find_drift_onset(timepoints, values) is None


# -- degenerate feature cleaning ----------------------------------------


def test_drop_degenerate_features_removes_constant_and_all_nan():
    import numpy as np

    from utils.data_loading import drop_degenerate_features

    frame = pd.DataFrame(
        {
            "good": [1.0, 2.0, 3.0],
            "constant": [5.0, 5.0, 5.0],
            "all_nan": [np.nan, np.nan, np.nan],
            "also_good": [4.0, 5.0, 6.0],
        }
    )
    out, kept = drop_degenerate_features(
        frame, list(frame.columns), verbose=False
    )
    assert kept == ["good", "also_good"]
    assert "constant" not in out.columns
    assert "all_nan" not in out.columns


def test_drop_degenerate_features_respects_the_missing_threshold():
    import numpy as np

    from utils.data_loading import drop_degenerate_features

    frame = pd.DataFrame({"partly_missing": [1.0, 2.0, np.nan, 4.0]})
    # One value of four is missing, which is 0.25.
    _, strict = drop_degenerate_features(
        frame, ["partly_missing"], max_missing_fraction=0.0, verbose=False
    )
    _, lenient = drop_degenerate_features(
        frame, ["partly_missing"], max_missing_fraction=0.5, verbose=False
    )
    assert strict == []
    assert lenient == ["partly_missing"]


def test_drop_degenerate_features_ignores_columns_not_in_the_frame():
    from utils.data_loading import drop_degenerate_features

    frame = pd.DataFrame({"good": [1.0, 2.0]})
    _, kept = drop_degenerate_features(
        frame, ["good", "not_here"], verbose=False
    )
    assert kept == ["good"]


# -- mAP ----------------------------------------------------------------


def _map_frame(seed: int = 0) -> pd.DataFrame:
    """Two treatments pointing in different directions, three wells each.

    The default distance is cosine, which compares direction and ignores
    length. The two treatments therefore differ in which feature is high,
    not in how large both features are.
    """
    import numpy as np

    rng = np.random.default_rng(seed)
    rows = []
    for treatment, centre, wells in (
        ("A", (5.0, 0.0), ["B2", "C2", "D2"]),
        ("B", (0.0, 5.0), ["E2", "F2", "G2"]),
    ):
        for well in wells:
            rows.append(
                {
                    "Metadata_treatment": treatment,
                    "Metadata_Well": well,
                    "f1": centre[0] + rng.normal(0, 0.1),
                    "f2": centre[1] + rng.normal(0, 0.1),
                }
            )
    return pd.DataFrame(rows)


def test_average_precision_scores_separable_treatments_perfectly():
    from utils.metrics import average_precision_at_timepoint

    scores = average_precision_at_timepoint(_map_frame(), ["f1", "f2"])
    # The treatments point in different directions, so every replicate of a
    # treatment ranks above every well of the other one.
    assert scores["average_precision"].min() == pytest.approx(1.0)


def test_cosine_distance_cannot_see_a_purely_proportional_shift():
    """Document a real limitation of the default distance.

    Cosine ignores profile length, so a treatment that scales every feature
    by the same factor is invisible to it. Euclidean distance sees it. This
    matters when judging whether an mAP of ~0.5 means "no effect".
    """
    import numpy as np

    from utils.metrics import average_precision_at_timepoint

    rng = np.random.default_rng(0)
    rows = []
    for treatment, scale, wells in (
        ("A", 1.0, ["B2", "C2", "D2"]),
        ("B", 10.0, ["E2", "F2", "G2"]),
    ):
        for well in wells:
            rows.append(
                {
                    "Metadata_treatment": treatment,
                    "Metadata_Well": well,
                    "f1": scale * (1.0 + rng.normal(0, 0.01)),
                    "f2": scale * (1.0 + rng.normal(0, 0.01)),
                }
            )
    frame = pd.DataFrame(rows)

    cosine = average_precision_at_timepoint(frame, ["f1", "f2"])
    euclidean = average_precision_at_timepoint(
        frame, ["f1", "f2"], distance="euclidean"
    )
    assert cosine["average_precision"].mean() < 0.9
    assert euclidean["average_precision"].min() == pytest.approx(1.0)


def test_average_precision_rejects_missing_values():
    import numpy as np

    from utils.metrics import average_precision_at_timepoint

    frame = _map_frame()
    frame.loc[0, "f1"] = np.nan
    with pytest.raises(ValueError, match="NaN or infinite"):
        average_precision_at_timepoint(frame, ["f1", "f2"])


def test_average_precision_rejects_a_frame_with_no_replicates():
    from utils.metrics import average_precision_at_timepoint

    frame = _map_frame().drop_duplicates("Metadata_treatment")
    with pytest.raises(ValueError, match="replicate pairs"):
        average_precision_at_timepoint(frame, ["f1", "f2"])


def test_map_over_time_scores_each_timepoint():
    from utils.metrics import map_over_time

    frames = []
    for timepoint in (1, 2, 3):
        at_time = _map_frame(seed=timepoint)
        at_time["Metadata_Time"] = timepoint
        frames.append(at_time)
    out = map_over_time(
        pd.concat(frames, ignore_index=True), ["f1", "f2"], null_size=20
    )
    assert sorted(out["Metadata_Time"].unique()) == [1, 2, 3]
    assert "mean_average_precision" in out.columns


# -- module 4: cross validation and the shuffled-label null ---------------


def _death_mode_module():
    """Import the module 4 training script."""
    import sys
    from importlib import import_module
    from pathlib import Path

    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[1]
            / "4.predicting_cell_death_mode"
            / "scripts"
        ),
    )
    return import_module("train_death_mode")


def _death_mode_frame(n_timepoints: int = 6) -> pd.DataFrame:
    """Two classes, three wells each, separable features."""
    import numpy as np

    rng = np.random.default_rng(0)
    rows = []
    for label, centre, wells in (
        ("apoptosis", 0.0, ["I2", "J2", "K2"]),
        ("pyroptosis", 8.0, ["G3", "H3", "I3"]),
    ):
        for well in wells:
            for timepoint in range(n_timepoints):
                rows.append(
                    {
                        "Metadata_Well": well,
                        "Metadata_Time": timepoint,
                        "Metadata_death_mode": label,
                        "f1": centre + rng.normal(0, 0.3),
                        "f2": centre + rng.normal(0, 0.3),
                    }
                )
    return pd.DataFrame(rows)


def test_cross_validate_separates_well_and_row_accuracy():
    module = _death_mode_module()
    scored = module.cross_validate_by_well(
        _death_mode_frame(), ["f1", "f2"], "Metadata_death_mode",
        "Metadata_Well", seed=0,
    )
    assert set(scored) >= {"row_accuracy", "well_accuracy", "confusion_matrix"}
    # The classes are far apart, so both accuracies should be perfect.
    assert scored["well_accuracy"] == pytest.approx(1.0)
    assert scored["row_accuracy"] == pytest.approx(1.0)


def test_well_vote_gives_each_well_exactly_one_vote():
    module = _death_mode_module()
    frame = _death_mode_frame(n_timepoints=10)
    scored = module.cross_validate_by_well(
        frame, ["f1", "f2"], "Metadata_death_mode", "Metadata_Well", seed=0
    )
    # Six wells in, six votes out, regardless of how many timepoints each has.
    assert len(scored["well_votes"]) == frame["Metadata_Well"].nunique() == 6


def test_shuffling_labels_keeps_each_well_on_one_label():
    """The shuffle must move a label per WELL, never per row.

    Shuffling per row would leave the other rows of a well carrying the true
    label, so the model could recover it and the null would be too high.
    """
    module = _death_mode_module()
    n_timepoints = 6
    frame = _death_mode_frame(n_timepoints=n_timepoints)

    scored = module.cross_validate_by_well(
        frame, ["f1", "f2"], "Metadata_death_mode", "Metadata_Well",
        seed=1, shuffle_labels=True,
    )

    # Every well casts exactly one vote, so a per-well shuffle leaves the
    # number of wells per class unchanged: 3 and 3 here.
    votes = scored["well_votes"]
    assert sorted(votes["true"].value_counts().tolist()) == [3, 3]

    # The confusion matrix counts ROWS. If labels had been shuffled per row,
    # a class total would not be a whole number of wells. Each class total
    # must stay a multiple of the timepoints per well.
    matrix = scored["confusion_matrix"]
    for class_total in matrix.sum(axis=1):
        assert class_total % n_timepoints == 0


def test_shuffled_labels_destroy_the_signal_on_average():
    module = _death_mode_module()
    frame = _death_mode_frame()

    real = module.cross_validate_by_well(
        frame, ["f1", "f2"], "Metadata_death_mode", "Metadata_Well", seed=0
    )["well_accuracy"]
    nulls = [
        module.cross_validate_by_well(
            frame, ["f1", "f2"], "Metadata_death_mode", "Metadata_Well",
            seed=seed, shuffle_labels=True,
        )["well_accuracy"]
        for seed in range(8)
    ]
    import numpy as np

    # The real score beats the average shuffled one on separable data.
    assert real > float(np.mean(nulls))


# -- module 3: distance and onset ----------------------------------------


def _onset_module():
    """Import the module 3 onset script."""
    import sys
    from importlib import import_module
    from pathlib import Path

    sys.path.insert(
        0,
        str(
            Path(__file__).resolve().parents[1]
            / "3.compare_sytox_to_CL"
            / "scripts"
        ),
    )
    return import_module("onset_timing")


def test_euclidean_distance_measures_how_far():
    import numpy as np

    module = _onset_module()
    values = np.array([[3.0, 4.0]])
    centroids = np.array([[0.0, 0.0]])
    expected = ((9.0 + 16.0) / 2.0) ** 0.5
    got = module._pairwise_distance(values, centroids, "euclidean")
    assert got[0] == pytest.approx(expected)


def test_cosine_distance_ignores_how_far():
    """Two points on the same ray have zero cosine distance."""
    import numpy as np

    module = _onset_module()
    values = np.array([[2.0, 2.0], [20.0, 20.0]])
    centroids = np.array([[1.0, 1.0], [1.0, 1.0]])
    got = module._pairwise_distance(values, centroids, "cosine")
    assert got == pytest.approx([0.0, 0.0], abs=1e-9)


def test_cosine_distance_sees_a_change_of_direction():
    import numpy as np

    module = _onset_module()
    values = np.array([[1.0, 0.0]])
    centroids = np.array([[0.0, 1.0]])
    # At right angles the similarity is 0, so the distance is 1.
    got = module._pairwise_distance(values, centroids, "cosine")
    assert got[0] == pytest.approx(1.0)


def test_pairwise_distance_rejects_an_unknown_metric():
    import numpy as np

    module = _onset_module()
    with pytest.raises(ValueError, match="euclidean"):
        module._pairwise_distance(
            np.zeros((1, 2)), np.zeros((1, 2)), "manhattan"
        )


def test_find_onset_needs_a_sustained_departure():
    module = _onset_module()
    trace = pd.DataFrame(
        {
            "Metadata_Time": range(1, 11),
            "distance": [0, 0, 5, 0, 0, 5, 5, 5, 5, 5],
            "envelope": [1] * 10,
        }
    )
    # The lone spike at timepoint 3 must not count; the run starts at 6.
    assert module.find_onset(trace, consecutive=3) == 6


def test_find_onset_returns_none_when_a_well_never_departs():
    module = _onset_module()
    trace = pd.DataFrame(
        {
            "Metadata_Time": range(1, 6),
            "distance": [0.1] * 5,
            "envelope": [1.0] * 5,
        }
    )
    assert module.find_onset(trace, consecutive=2) is None


def test_control_distance_traces_needs_control_wells():
    module = _onset_module()
    frame = pd.DataFrame(
        {
            "Metadata_Well": ["C2", "D2"],
            "Metadata_Time": [1, 1],
            "Metadata_treatment": ["UM5856_10", "UM5856_10"],
            "f1": [1.0, 2.0],
        }
    )
    with pytest.raises(ValueError, match="No control wells"):
        module.control_distance_traces(frame, ["f1"], baseline_timepoints=1)


# -- the shared analysis window, end to end ------------------------------


@pytest.fixture
def isolated_config(tmp_path, monkeypatch):
    """Point the config directory at a temporary copy.

    Without this a round-trip test would write a real
    config/analysis_window.yaml and silently retune every module.
    """
    import shutil

    from utils.config import CONFIG_FILE_NAME, repo_root

    config_dir = tmp_path / "config"
    config_dir.mkdir()
    shutil.copy(
        repo_root() / "config" / CONFIG_FILE_NAME,
        config_dir / CONFIG_FILE_NAME,
    )
    monkeypatch.setenv("PYROPTOSIS_CONFIG_DIR", str(config_dir))
    return config_dir


def test_window_falls_back_to_the_committed_config(isolated_config):
    """With no override file, the window comes from analysis_config.yaml."""
    from utils.config import load_config

    config = load_config(isolated_config / "analysis_config.yaml")
    assert config.window.start_timepoint == 1
    assert config.window.end_timepoint == 288


def test_writing_a_window_changes_what_every_module_reads(isolated_config):
    """The round trip the whole repository depends on."""
    from utils.config import load_config, write_analysis_window

    written = write_analysis_window(
        start_timepoint=1,
        end_timepoint=69,
        source="test",
        reason="control drift begins at timepoint 70",
    )
    assert written.parent == isolated_config

    config = load_config(isolated_config / "analysis_config.yaml")
    assert config.window.start_timepoint == 1
    assert config.window.end_timepoint == 69
    assert config.window.source == "test"
    # The reason travels with the window so a figure can state WHY it was
    # cut, not only what it was cut to.
    assert "control drift" in config.window.reason


def test_an_invalid_window_is_never_written(isolated_config):
    """Validation happens before the file is written, not after."""
    from utils.config import WINDOW_FILE_NAME, write_analysis_window

    with pytest.raises(ValueError):
        write_analysis_window(
            start_timepoint=100,
            end_timepoint=50,
            source="test",
            reason="reversed",
        )
    assert not (isolated_config / WINDOW_FILE_NAME).is_file()


def test_a_written_window_actually_restricts_data(isolated_config):
    """End to end: write a window, then load data through it."""
    from utils.config import load_config, write_analysis_window
    from utils.data_loading import restrict_to_window

    write_analysis_window(
        start_timepoint=5,
        end_timepoint=10,
        source="test",
        reason="a slice in the middle",
    )
    config = load_config(isolated_config / "analysis_config.yaml")

    frame = pd.DataFrame({"Metadata_Time": range(1, 21), "value": range(20)})
    restricted = restrict_to_window(frame, config.window)
    assert restricted["Metadata_Time"].min() == 5
    assert restricted["Metadata_Time"].max() == 10
    assert len(restricted) == 6


# -- results files remember their window ---------------------------------


def _window(start=1, end=288, source="test"):
    from utils.config import AnalysisWindow

    return AnalysisWindow(start, end, source, "")


def test_results_carry_the_window_they_were_computed_under(tmp_path):
    from utils.results import read_results, window_of, write_results

    frame = pd.DataFrame({"feature_set": ["hci"], "score": [0.9]})
    path = write_results(frame, tmp_path / "r.parquet", _window(1, 69))

    assert window_of(read_results(path)) == (1, 69)


def test_reading_under_a_different_window_warns(tmp_path, capsys):
    from utils.results import read_results, write_results

    path = write_results(
        pd.DataFrame({"score": [0.9]}), tmp_path / "r.parquet", _window(1, 69)
    )
    read_results(path, _window(1, 288))
    assert "WARNING" in capsys.readouterr().out


def test_reading_under_a_different_window_can_raise(tmp_path):
    from utils.results import read_results, write_results

    path = write_results(
        pd.DataFrame({"score": [0.9]}), tmp_path / "r.parquet", _window(1, 69)
    )
    with pytest.raises(ValueError, match="1-69"):
        read_results(path, _window(1, 288), strict=True)


def test_matching_windows_are_silent(tmp_path, capsys):
    from utils.results import read_results, write_results

    path = write_results(
        pd.DataFrame({"score": [0.9]}), tmp_path / "r.parquet", _window(1, 69)
    )
    read_results(path, _window(1, 69))
    assert capsys.readouterr().out == ""


def test_an_unstamped_file_says_so_rather_than_passing_silently(tmp_path, capsys):
    """A file written before stamping must not look like a match."""
    from utils.results import read_results

    path = tmp_path / "old.parquet"
    pd.DataFrame({"score": [0.9]}).to_parquet(path, index=False)

    read_results(path, _window(1, 288))
    assert "predates window stamping" in capsys.readouterr().out


def test_a_missing_results_file_names_the_fix(tmp_path):
    from utils.results import read_results

    with pytest.raises(FileNotFoundError, match="Run the module"):
        read_results(tmp_path / "absent.parquet")


def test_run_settings_are_stamped_and_reported(tmp_path, capsys):
    """A coarse smoke run must be distinguishable from a full one."""
    from utils.results import read_results, settings_of, write_results

    path = write_results(
        pd.DataFrame({"score": [0.9]}),
        tmp_path / "r.parquet",
        _window(1, 288),
        settings={"time_step": 48, "null_repeats": 2},
    )
    frame = read_results(path, _window(1, 288))
    assert settings_of(frame) == {"time_step": 48, "null_repeats": 2}
    assert "time_step=48" in capsys.readouterr().out


def test_settings_of_an_unstamped_file_is_empty(tmp_path):
    from utils.results import settings_of

    path = tmp_path / "old.parquet"
    pd.DataFrame({"score": [0.9]}).to_parquet(path, index=False)
    assert settings_of(pd.read_parquet(path)) == {}


# -- module 4: held-out calls and their stability ------------------------



def _three_class_frame(n_wells_per_class=3, n_times=4, seed=0):
    """Build a frame where two features separate three classes cleanly."""
    import numpy as np

    rng = np.random.default_rng(seed)
    centres = {"control": (0.0, 0.0), "apoptosis": (5.0, 0.0), "pyroptosis": (0.0, 5.0)}
    rows = []
    well_id = 0
    for label, (cx, cy) in centres.items():
        for _ in range(n_wells_per_class):
            well_id += 1
            well = f"W{well_id}"
            for t in range(1, n_times + 1):
                rows.append(
                    {
                        "Metadata_Well": well,
                        "Metadata_Time": t,
                        "Metadata_treatment": f"drug_{label}",
                        "Metadata_death_mode": label,
                        "f1": cx + rng.normal(0, 0.1),
                        "f2": cy + rng.normal(0, 0.1),
                    }
                )
    return pd.DataFrame(rows)


def test_a_separable_held_out_call_is_fully_stable():
    """A compound sitting on a class centre must not flip when a well drops."""
    module = _death_mode_module()
    labelled = _three_class_frame()

    # A held-out compound placed exactly on the pyroptosis centre.
    held_out = pd.DataFrame(
        {
            "Metadata_Well": ["H1"] * 4,
            "Metadata_Time": range(1, 5),
            "Metadata_treatment": ["mystery"] * 4,
            "f1": [0.0, 0.05, -0.05, 0.0],
            "f2": [5.0, 4.95, 5.05, 5.0],
        }
    )

    stability = module.held_out_stability(
        labelled, held_out, ["f1", "f2"], "Metadata_death_mode", seed=0
    )
    assert stability.loc["mystery", "call"] == "pyroptosis"
    assert stability.loc["mystery", "agreement"] == pytest.approx(1.0)


def test_an_ambiguous_held_out_call_is_reported_as_less_stable():
    """A compound between two classes must not be reported as a firm call."""
    module = _death_mode_module()
    labelled = _three_class_frame()

    # Equidistant from apoptosis (5,0) and pyroptosis (0,5).
    held_out = pd.DataFrame(
        {
            "Metadata_Well": ["H1"] * 4,
            "Metadata_Time": range(1, 5),
            "Metadata_treatment": ["ambiguous"] * 4,
            "f1": [2.5, 2.5, 2.5, 2.5],
            "f2": [2.5, 2.5, 2.5, 2.5],
        }
    )

    stability = module.held_out_stability(
        labelled, held_out, ["f1", "f2"], "Metadata_death_mode", seed=0
    )
    row = stability.loc["ambiguous"]
    # The probability it assigns its own top class must stay modest, rather
    # than the near-certainty a separable compound earns.
    assert row["p_max"] < 0.9


def test_stability_refits_once_per_training_well():
    module = _death_mode_module()
    labelled = _three_class_frame(n_wells_per_class=3)
    held_out = pd.DataFrame(
        {
            "Metadata_Well": ["H1"],
            "Metadata_Time": [1],
            "Metadata_treatment": ["mystery"],
            "f1": [0.0],
            "f2": [5.0],
        }
    )
    stability = module.held_out_stability(
        labelled, held_out, ["f1", "f2"], "Metadata_death_mode", seed=0
    )
    # 9 training wells, and dropping any one still leaves all three classes.
    assert stability.loc["mystery", "n_fits"] == 9


def test_stability_skips_a_fold_that_would_lose_a_class():
    """Dropping the only well of a class makes a fold incomparable."""
    module = _death_mode_module()
    labelled = _three_class_frame(n_wells_per_class=3)
    # Reduce control to a single well.
    controls = labelled.loc[labelled["Metadata_death_mode"] == "control"]
    keep = controls["Metadata_Well"].unique()[0]
    labelled = labelled.loc[
        (labelled["Metadata_death_mode"] != "control")
        | (labelled["Metadata_Well"] == keep)
    ]
    held_out = pd.DataFrame(
        {
            "Metadata_Well": ["H1"],
            "Metadata_Time": [1],
            "Metadata_treatment": ["mystery"],
            "f1": [0.0],
            "f2": [5.0],
        }
    )
    stability = module.held_out_stability(
        labelled, held_out, ["f1", "f2"], "Metadata_death_mode", seed=0
    )
    # 7 wells, but the fold dropping the lone control well is skipped.
    assert stability.loc["mystery", "n_fits"] == 6


def test_held_out_evaluation_needs_both_sides_of_the_split():
    module = _death_mode_module()
    labelled = _three_class_frame()
    labelled["Metadata_split"] = "train"
    assert (
        module.evaluate_on_test_wells(labelled, ["f1", "f2"], seed=0) is None
    )


def test_held_out_evaluation_scores_only_the_test_wells():
    module = _death_mode_module()
    labelled = _three_class_frame()
    wells = sorted(labelled["Metadata_Well"].unique())
    # One well of each class into test, so the scoring is balanced.
    test_wells = {wells[0], wells[3], wells[6]}
    labelled["Metadata_split"] = [
        "test" if w in test_wells else "train"
        for w in labelled["Metadata_Well"]
    ]

    scored = module.evaluate_on_test_wells(labelled, ["f1", "f2"], seed=0)
    assert scored["test_wells"] == 3
    assert scored["train_wells"] == 6
    assert set(scored["per_well"]) == test_wells
    # The classes are cleanly separable, so every test well must be right.
    assert scored["well_accuracy"] == pytest.approx(1.0)


def test_no_two_test_helpers_share_a_name():
    """A redefined helper silently changes what earlier tests assert.

    This happened: a second _labelled_frame shadowed the first, and two
    passing tests began exercising the wrong fixture while still looking
    like they tested their own.
    """
    import ast
    import collections
    from pathlib import Path

    source = Path(__file__).read_text()
    names = [
        node.name
        for node in ast.parse(source).body
        if isinstance(node, ast.FunctionDef)
    ]
    duplicates = [
        name for name, count in collections.Counter(names).items() if count > 1
    ]
    assert duplicates == [], f"redefined in this file: {duplicates}"


# -- figures remember what they were drawn from --------------------------


def test_a_figure_stamp_round_trips_through_a_png(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.results import figure_stamp, read_figure_stamp

    stamp = figure_stamp(
        _window(1, 69), "results.parquet", {"time_step": 8}
    )
    path = tmp_path / "f.png"
    fig, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    fig.savefig(path, metadata=stamp)
    plt.close(fig)

    read_back = read_figure_stamp(path)
    assert read_back["window_start"] == "1"
    assert read_back["window_end"] == "69"
    assert read_back["results_source"] == "results.parquet"
    assert '"time_step": 8' in read_back["results_settings"]


def test_an_unstamped_figure_reads_as_empty(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.results import read_figure_stamp

    path = tmp_path / "f.png"
    fig, axis = plt.subplots()
    axis.plot([0, 1], [0, 1])
    fig.savefig(path)
    plt.close(fig)

    # Must be empty rather than raising, so the audit can call it stale.
    assert read_figure_stamp(path) == {}


def test_reading_a_stamp_from_a_file_that_is_not_a_png_is_empty(tmp_path):
    from utils.results import read_figure_stamp

    path = tmp_path / "not_an_image.png"
    path.write_text("this is not a png")
    assert read_figure_stamp(path) == {}


def test_audit_flags_an_underpowered_cross_check(tmp_path, monkeypatch):
    """A cross-check run too coarsely must not read as a negative result.

    A one-sided Wilcoxon over n paired timepoints cannot return a p-value
    below 1/2**n, so at 6 timepoints the floor is 0.016. A coarse run
    therefore reports a non-significant p-value for an effect that is
    there. That happened: intensity_across_channels at a time step of 12
    gave 6 timepoints and p = 0.078 for an effect that is p = 0.001 at a
    step of 4. The audit has to say so rather than let the number stand.
    """
    import importlib.util

    import pandas as pd

    from utils.config import AnalysisWindow, repo_root
    from utils.results import write_results

    spec = importlib.util.spec_from_file_location(
        "check_results_under_test", repo_root() / "check_results.py"
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    window = AnalysisWindow(1, 288, "test", "test")
    wanted = (window.start_timepoint, window.end_timepoint)

    too_few = tmp_path / "coarse.parquet"
    write_results(
        pd.DataFrame({"gain": [0.2]}),
        too_few,
        window,
        settings={"time_step": 4, "n_timepoints": 6},
    )
    status, problems = audit.describe(too_few, wanted)
    assert status == "stale"
    assert any("6 timepoints" in p for p in problems)
    # The message must name the p-value floor, so a reader can see that a
    # non-significant result at this size carries no information.
    assert any("0.016" in p for p in problems)

    enough = tmp_path / "fine.parquet"
    write_results(
        pd.DataFrame({"gain": [0.2]}),
        enough,
        window,
        settings={"time_step": 4, "n_timepoints": 18},
    )
    assert audit.describe(enough, wanted)[0] == "ok"


def test_no_script_hardcodes_a_timepoint_cutoff():
    """Discover the scripts rather than listing them.

    Four scripts were found hardcoding a cutoff of 69 or 100 timepoints,
    which silently ignored the window in force. They were fixed and a test
    was written naming those four. It did not catch the fifth,
    two_class_death_mode.py, which had the same bug: a test carrying a
    hardcoded list of files always lags the directory it is about.

    So this walks every script in the repository and looks for a literal
    comparison against a timepoint. A new script cannot escape it by not
    being on a list.
    """
    import re

    from utils.config import repo_root

    # Two forms, because the first version of this test caught only one.
    # A CUTOFF looks like `t < 100`, `Metadata_Time <= 69`, `.t>=100`.
    # A STRIDE looks like `sorted(...)[::24]`, which ignores the window just
    # as completely while containing no comparison at all. That form sat in
    # held_out_specification_check.py and this test passed over it.
    patterns = [
        re.compile(r"(?:Metadata_Time|\bt)\s*[<>]=?\s*\d+"),
        re.compile(r"\[::\d+\]"),
    ]
    offenders = []
    for script in sorted(repo_root().glob("*/scripts/*.py")):
        for number, line in enumerate(script.read_text().splitlines(), 1):
            stripped = line.strip()
            if stripped.startswith("#") or '"""' in stripped:
                continue
            # A comparison against a FLAG is the correct form, not a cutoff.
            if "_args." in line or "args." in line:
                continue
            if any(p.search(line) for p in patterns):
                offenders.append(f"{script.name}:{number}: {stripped}")

    assert not offenders, (
        "These lines pin a timepoint range to a literal, by comparison or "
        "by stride, which ignores the window in force. Take the timepoints "
        "from utils.config.narrowed_timepoints, or make it a flag:\n  "
        + "\n  ".join(offenders)
    )


def test_cross_checks_wire_their_flags_through_to_the_stamp():
    """A flag that is parsed but never used is the bug to guard against.

    Twice in this session a control was added that could not fire: a check
    appending to a list under the wrong name, and n_timepoints written into
    the rows rather than the settings stamp the audit reads. Both looked
    present. Parsing --block-shuffles without passing it to the shuffle
    loop, or without recording it, would fail the same way, and the symptom
    would be gain figures that still move between runs for no visible
    reason.

    This is a static check on purpose: running the scripts takes minutes
    each, which is why the earlier no-op controls survived.
    """
    from utils.config import repo_root

    scripts = [
        "channel_contribution",
        "feature_family_contribution",
        "intensity_across_channels",
        "specification_sweep",
    ]
    directory = repo_root() / "4.predicting_cell_death_mode" / "scripts"
    for name in scripts:
        source = (directory / f"{name}.py").read_text()
        assert "--block-shuffles" in source, f"{name} does not take the flag"
        assert "range(_args.block_shuffles)" in source, (
            f"{name} parses --block-shuffles but does not use it for the "
            "shuffle loop, so the floor is averaged over a fixed count"
        )
        assert '"block_shuffles": _args.block_shuffles' in source, (
            f"{name} does not record --block-shuffles in its settings "
            "stamp, so a reader cannot tell how well the floor was "
            "estimated"
        )
        # A hardcoded cutoff silently ignores the window in force.
        assert "narrowed_timepoints(" in source, (
            f"{name} must take its timepoints from narrowed_timepoints, "
            "which bounds any narrowing by the configured window"
        )


def test_audit_flags_a_thinly_estimated_grouping_floor(tmp_path):
    """Too few block shuffles inflate every gain, and silently.

    A coarse time step at least shows up as a jagged curve. A thin floor
    shows up as nothing: the gain is simply too large, and a reader has no
    way to see it from the number. At 3 shuffles CL640 Intensity read
    +0.262 against a floor of 0.478; at 15 it read +0.217 against 0.524.
    Every gain this session reported before that correction was inflated by
    roughly 0.05.
    """
    import importlib.util

    import pandas as pd

    from utils.config import AnalysisWindow, repo_root
    from utils.results import write_results

    spec = importlib.util.spec_from_file_location(
        "check_results_shuffles", repo_root() / "check_results.py"
    )
    audit = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit)

    window = AnalysisWindow(1, 288, "test", "test")
    wanted = (window.start_timepoint, window.end_timepoint)

    def written(shuffles: int):
        path = tmp_path / f"shuffles_{shuffles}.parquet"
        write_results(
            pd.DataFrame({"gain_above_floor": [0.26]}),
            path,
            window,
            settings={
                "time_step": 4,
                "n_timepoints": 18,
                "block_shuffles": shuffles,
            },
        )
        return path

    status, problems = audit.describe(written(3), wanted)
    assert status == "stale"
    assert any("block_shuffles=3" in p for p in problems)
    # The message must say the gain is unreliable in EITHER direction.
    # It used to assert that the message name which way the bias runs,
    # which was the wrong requirement: measuring it showed the estimate is
    # unbiased and merely noisy, so a message naming a direction would be
    # telling the reader something false.
    assert any("either direction" in p for p in problems), problems
    assert not any("UNDERESTIMATES" in p for p in problems), (
        "the audit must not claim a direction the measurement does not "
        "support"
    )

    assert audit.describe(written(15), wanted)[0] == "ok"


def test_hours_are_withheld_until_the_interval_is_confirmed():
    """An unconfirmed interval must never become an axis label.

    The config carried a null minutes_per_timepoint for most of this
    project's life, with a note saying the upstream README's figure
    disagreed with the data. The risk through all of it was that someone
    would fill the number in from the README and every timing claim would
    silently acquire a wrong unit. So the accessor is gated on the
    confirmed flag rather than on the value being present: a value without
    the flag reads as unknown.
    """
    from utils.config import AnalysisWindow, Config

    window = AnalysisWindow(1, 288, "test", "test")

    confirmed = Config(
        {"time": {"minutes_per_timepoint": 10,
                  "minutes_per_timepoint_is_confirmed": True}},
        window,
    )
    assert confirmed.minutes_per_timepoint == 10.0
    assert confirmed.hours(288) == 48.0
    assert confirmed.time_label(69) == "tp 69 (11.5 h)"

    # A value present but NOT confirmed must read as unknown.
    guessed = Config(
        {"time": {"minutes_per_timepoint": 11,
                  "minutes_per_timepoint_is_confirmed": False}},
        window,
    )
    assert guessed.minutes_per_timepoint is None
    assert guessed.hours(288) is None
    assert guessed.time_label(69) == "tp 69"

    # And so must a config with no time block at all.
    silent = Config({}, window)
    assert silent.minutes_per_timepoint is None
    assert silent.time_label(69) == "tp 69"


def test_the_repository_agrees_with_the_instrument():
    """The live config must carry the value the protocol states.

    If someone edits config/analysis_config.yaml to a different interval,
    every hours figure in the READMEs becomes wrong at once. This pins it
    to the instrument's own protocol file, quoted in that config's comment:
    Interval="PT10M", Iteration="288".
    """
    from utils.config import load_config

    config = load_config()
    assert config.minutes_per_timepoint == 10.0, (
        "The acquisition protocol states PT10M. Changing this invalidates "
        "every timing claim in the READMEs; update them together."
    )
    assert config.hours(288) == 48.0


def test_run_all_lets_the_audit_decide_whether_it_succeeded():
    """A green pipeline that is not green is worse than a red one.

    The first end-to-end run of run_all.sh after this session's changes
    exited 0 while leaving a stale headline: it passed --block-shuffles 6
    to death_mode_over_time.py, below the threshold the audit enforces, and
    then called check_results.py without --strict, so the audit printed
    STALE and the script reported success anyway.

    Both halves of that are checked here, because fixing either alone still
    leaves a pipeline that can lie about its own result.
    """
    from utils.config import repo_root

    script = (repo_root() / "run_all.sh").read_text()

    assert "check_results.py --strict" in script, (
        "run_all.sh must call the audit with --strict, or it exits 0 while "
        "its own output is stale"
    )
    assert "--block-shuffles 6" not in script, (
        "run_all.sh hardcoded a shuffle count below the audit's threshold, "
        "so the pipeline produced a file it then rejected"
    )
    # Every shuffle count the pipeline passes should come from a variable,
    # so raising it is one edit rather than a hunt.
    import re

    literals = re.findall(r"--block-shuffles (\d+)", script)
    assert not literals, (
        "these --block-shuffles values are literals rather than variables, "
        f"so they drift from the audit's threshold: {literals}"
    )


def test_an_unconfirmed_interval_never_reaches_a_figure():
    """A reader cannot tell a labelled axis from an assumed one.

    Every figure here used frame numbers while the interval was unknown,
    which was unreadable but honest. Now that it is confirmed the axes
    carry hours, and the guard that matters is the one keeping a guess off
    them: a plot saying "hours" is read as fact, and nothing on the page
    tells the reader where the number came from.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from utils.config import AnalysisWindow, Config
    from utils.plotting import label_time_axis

    window = AnalysisWindow(1, 288, "test", "test")
    confirmed = Config(
        {"time": {"minutes_per_timepoint": 10,
                  "minutes_per_timepoint_is_confirmed": True}},
        window,
    )
    guessed = Config(
        {"time": {"minutes_per_timepoint": 11,
                  "minutes_per_timepoint_is_confirmed": False}},
        window,
    )

    figure, axis = plt.subplots()
    assert label_time_axis(axis, confirmed) is True
    assert "10 min apart" in axis.get_xlabel()
    plt.close(figure)

    # A value present but unconfirmed leaves the axis in frame numbers.
    figure, axis = plt.subplots()
    assert label_time_axis(axis, guessed) is False
    assert axis.get_xlabel() == "timepoint"
    plt.close(figure)

    # hours=False keeps the label and drops the scale, for stacked panels.
    figure, axis = plt.subplots()
    assert label_time_axis(axis, confirmed, hours=False) is False
    assert "10 min apart" in axis.get_xlabel()
    plt.close(figure)


def test_every_stamped_script_is_in_the_pipeline():
    """A script nobody runs produces a file nobody refreshes.

    held_out_specification_check.py wrote a stamped results file and was
    not in run_all.sh, so the audit would have checked a file the pipeline
    never regenerated: it would read "ok" right up until the window changed
    and then stay stale forever, because nothing recomputed it.

    So every script that calls write_results must appear in run_all.sh.
    """
    from utils.config import repo_root

    root = repo_root()
    pipeline = (root / "run_all.sh").read_text()

    missing = []
    for script in sorted(root.glob("*/scripts/*.py")):
        source = script.read_text()
        if "write_results(" not in source:
            continue
        if script.name not in pipeline:
            missing.append(f"{script.parent.parent.name}/{script.name}")

    assert not missing, (
        "These scripts write stamped results but run_all.sh never runs "
        "them, so their files go stale with nothing to refresh them:\n  "
        + "\n  ".join(missing)
    )


def test_the_split_is_stratified_and_reproducible():
    """The first-pass split must hold every class on both sides.

    A split that put all of one class in train would make the test set
    unable to say anything about it, and the failure would look like a
    good score rather than an error.

    This reads the committed split rather than regenerating it, because
    what the modules actually use is the file on disk.
    """
    import json

    from utils.config import repo_root

    split = json.loads((repo_root() / "config" / "well_split.json").read_text())

    for side in ("train", "test", "held_out"):
        assert side in split, f"the split is missing its {side} list"

    train, test = set(split["train"]), set(split["test"])
    held = set(split["held_out"])

    assert not train & test, f"wells in both train and test: {train & test}"
    assert not train & held, f"wells in both train and held_out: {train & held}"
    assert not test & held, f"wells in both test and held_out: {test & held}"
    assert len(test) >= 3, "too few test wells to say anything"
    assert "seed" in split, "the split must record its seed to be reproducible"


def test_the_plate_confound_is_recorded_where_it_is_read():
    """Death mode is perfectly confounded with plate column here.

    Every pyroptosis well sits in column 3 and every apoptosis well in
    column 2, so no split can separate class from position and a raw
    accuracy from this plate means little on its own. That is the reason
    the headline statistic is a gain above a grouping floor, and it has to
    stay written down next to the numbers it governs: someone reading an
    accuracy of 0.845 without it will draw the wrong conclusion.
    """
    from utils.config import repo_root

    readme = (repo_root() / "README.md").read_text()
    assert "confounded with plate column" in readme, (
        "the plate confound must stay documented in the root README; it is "
        "the reason every headline number is a gain and not an accuracy"
    )


def test_the_readme_table_matches_the_file_that_produced_it():
    """A number typed into a README drifts silently from its source.

    The audit checks that every results file matches the window in force.
    Nothing checked that the READMEs match the results files, and they had
    already come apart: module 4's early-window table gave grouping floors
    of 0.659 and 0.579 while death_mode_over_time.parquet said 0.651 and
    0.571, left over from a run with a different shuffle count.

    That is the same class of error as the earlier "First holds 0.8"
    column, which no script produced. A number in prose has no provenance
    unless something re-derives it.
    """
    import re

    import pandas as pd

    from utils.config import repo_root

    root = repo_root()
    results = root / "4.predicting_cell_death_mode" / "results"
    path = results / "death_mode_over_time.parquet"
    if not path.is_file():
        import pytest

        pytest.skip("the headline results file has not been generated yet")

    frame = pd.read_parquet(path)
    early = frame[frame["Metadata_Time"] < 100]

    readme = (root / "4.predicting_cell_death_mode" / "README.md").read_text()

    for label, feature_set in (("HCI", "hci"), ("SYTOX", "single_marker")):
        # Scope to the early-window table. The first attempt at this test
        # matched the first | HCI | row anywhere in the file, which is a
        # different table, and the mismatch it reported was its own bug.
        section = readme[readme.index("| Feature set | Real | Grouping floor | Gain | p |"):]
        # Four columns, not three. The p column used to sit outside this
        # pattern, so the README's own sentence below the table, saying
        # these numbers are checked by a test, was true of the accuracy,
        # the floor and the gain but not of the p-value beside them.
        row = re.search(
            rf"^\| {label} \| ([\d.]+) \| ([\d.]+) \| ([+-][\d.]+) \| "
            rf"([\d.]+) \|",
            section,
            re.MULTILINE,
        )
        assert row, f"the early-window table has no {label} row"
        stated_accuracy, stated_floor, stated_gain, stated_p = (
            float(row.group(1)),
            float(row.group(2)),
            float(row.group(3)),
            float(row.group(4)),
        )

        group = early[early["feature_set"] == feature_set]
        actual_accuracy = group["balanced_accuracy"].mean()
        actual_floor = group["block_accuracy"].mean()
        actual_gain = actual_accuracy - actual_floor

        from scipy import stats as _stats

        actual_p = float(
            _stats.wilcoxon(
                group["balanced_accuracy"] - group["block_accuracy"],
                alternative="greater",
            ).pvalue
        )

        for name, stated, actual in (
            ("accuracy", stated_accuracy, actual_accuracy),
            ("floor", stated_floor, actual_floor),
            ("gain", stated_gain, actual_gain),
            ("p value", stated_p, actual_p),
        ):
            assert abs(stated - actual) < 0.002, (
                f"module 4's README states a {label} {name} of {stated:.3f} "
                f"but the results file gives {actual:.3f}. Re-run the module "
                "and update the table together."
            )


def test_the_pooled_table_matches_its_file():
    """The pooled table drifted furthest, so it is checked too.

    It stated HCI 0.847/0.724 and SYTOX 0.778/0.593 while the file gives
    0.909/0.800 and 0.782/0.670, and the SYTOX row had no producer at all
    until test_plate_position.py was made to score both feature sets.
    """
    import re

    import pandas as pd

    from utils.config import repo_root

    root = repo_root()
    path = (
        root / "4.predicting_cell_death_mode" / "results" / "plate_position.parquet"
    )
    if not path.is_file():
        import pytest

        pytest.skip("the plate-position file has not been generated yet")

    frame = pd.read_parquet(path)
    by_check = frame.set_index("check")

    needed = {"block_shuffle_hci", "block_shuffle_single_marker"}
    missing = needed - set(by_check.index)
    assert not missing, (
        "plate_position.parquet is missing rows the README quotes: "
        f"{sorted(missing)}. Both feature sets must come from one run, "
        "because each is read against its own floor."
    )

    readme = (root / "4.predicting_cell_death_mode" / "README.md").read_text()
    section = readme[
        readme.index("| Feature set | Real | Grouping floor | Gain from correct labels |"):
    ]

    for label, check in (
        ("HCI", "block_shuffle_hci"),
        ("SYTOX", "block_shuffle_single_marker"),
    ):
        row = re.search(
            rf"^\| {label} \| ([\d.]+) \| ([\d.]+) \| ([+-][\d.]+) \|",
            section,
            re.MULTILINE,
        )
        assert row, f"the pooled table has no {label} row"
        for name, stated, actual in (
            ("accuracy", float(row.group(1)), by_check.loc[check, "accuracy"]),
            ("floor", float(row.group(2)), by_check.loc[check, "grouping_floor"]),
            ("gain", float(row.group(3)), by_check.loc[check, "gain_above_floor"]),
        ):
            assert abs(stated - actual) < 0.002, (
                f"the pooled table states a {label} {name} of {stated:.3f} "
                f"but plate_position.parquet gives {actual:.3f}"
            )


def test_the_two_readmes_do_not_contradict_each_other():
    """The same quantity must read the same in both READMEs.

    The root README carried the pooled table twice: one copy gave HCI
    0.847 with a floor of 0.724, the next gave 0.909 and 0.800, and both
    were on the same page. A correction had landed in one and not the
    other, which is the third time that has happened here.

    Rather than compare prose, this pins the figures that appear in both
    files to the one file that produces them.
    """
    import re

    import pandas as pd

    from utils.config import repo_root

    root = repo_root()
    path = (
        root / "4.predicting_cell_death_mode" / "results" / "plate_position.parquet"
    )
    if not path.is_file():
        import pytest

        pytest.skip("the plate-position file has not been generated yet")

    by_check = pd.read_parquet(path).set_index("check")
    hci_accuracy = by_check.loc["block_shuffle_hci", "accuracy"]
    hci_floor = by_check.loc["block_shuffle_hci", "grouping_floor"]
    position = by_check.loc["position_only", "accuracy"]

    readme = (root / "README.md").read_text()

    # The superseded values must not survive anywhere in the root README.
    for stale, current in (("0.847", hci_accuracy), ("0.724", hci_floor)):
        for line in readme.splitlines():
            if stale in line and "+0.123" not in line and "15, 24" not in line:
                # The history table is allowed to quote old gains, but not
                # to present an old accuracy or floor as current.
                assert not re.match(r"^\| (real|moved between|HCI) ", line), (
                    f"the root README still presents {stale} as current; "
                    f"the file gives {current:.3f}"
                )

    assert f"{position:.3f}" in readme, (
        f"the root README should quote the position-only accuracy "
        f"{position:.3f} from the results file"
    )


def test_no_readme_quotes_a_file_the_audit_rejects():
    """Numbers from a file the audit flags must not be stated as fact.

    Module 1's README quoted HCI +0.079 and SYTOX -0.094 from
    death_mode_window69.parquet while check_results.py was already printing
    that the file's grouping floor came from 6 block shuffles, too few to
    pin it. The floor estimate at that count has a standard deviation of
    0.055, so every gain in the file is unreliable by about 0.05 in either
    direction. The warning was on screen and the claim was written anyway.

    So: any results file a README names must pass the audit's own settings
    checks, whatever its window.
    """

    import check_results as audit
    import pandas as pd

    from utils.config import repo_root

    root = repo_root()
    readmes = {p: p.read_text() for p in root.glob("*/README.md")}
    readmes[root / "README.md"] = (root / "README.md").read_text()

    problems = []
    for results in sorted(root.glob("*/results/*.parquet")):
        quoted_in = [p for p, text in readmes.items() if results.name in text]
        if not quoted_in:
            continue
        frame = pd.read_parquet(results)
        settings = audit.settings_of(frame) if hasattr(audit, "settings_of") else None
        if settings is None:
            import json

            settings = json.loads(frame["Meta_settings"].iloc[0])
        shuffles = settings.get("block_shuffles")
        if shuffles is not None and shuffles < audit.MIN_BLOCK_SHUFFLES:
            problems.append(
                f"{results.name} has block_shuffles={shuffles} and is quoted "
                f"in {', '.join(p.parent.name or 'root' for p in quoted_in)}"
            )

    assert not problems, (
        "a README quotes numbers from a file whose grouping floor is too "
        "thinly estimated, so every gain in it is unreliable:\n  "
        + "\n  ".join(problems)
    )


def test_module_2_tables_match_their_file():
    """Module 2's numbers were correct; this keeps them that way.

    Every drift found in this repository was in module 4, and all of it
    had one cause: files regenerated at changed settings while the prose
    stayed. Module 2 did not drift because its results file was not
    re-run, which is luck rather than a property of the module.
    """
    import re

    import pandas as pd
    from scipy.stats import wilcoxon

    from utils.config import repo_root

    root = repo_root()
    path = root / "2.EDA" / "results" / "map_over_time.parquet"
    if not path.is_file():
        import pytest

        pytest.skip("the mAP results file has not been generated yet")

    frame = pd.read_parquet(path)
    readme = (root / "2.EDA" / "README.md").read_text()

    # The per-treatment mAP table.
    per_treatment = (
        frame[frame["feature_set"] == "hci"]
        .groupby("Metadata_treatment")["mean_average_precision"]
        .mean()
    )
    # Every row of the table, read FROM the table. This used to be a list
    # of three treatments against a table of eight, and the five it left
    # out included both nigericin arms and staurosporine, which is to say
    # the active conditions the section's argument turns on. A list is how
    # that happens: it is written once against the table of the day and
    # never grows with it. Deriving the rows removes the failure mode, and
    # a row added to the table is checked without anyone remembering to.
    def normalise(name):
        return re.sub(r"[^a-z0-9]", "", name.lower())

    start = readme.find("| Treatment | mAP | quiet? |")
    assert start != -1, "module 2's README no longer carries the mAP table"
    section = readme[start : start + 700]
    rows = re.findall(
        r"^\| \*{0,2}([A-Za-z][^|*]*?)\*{0,2} \| \*{0,2}([\d.]+)\*{0,2} \|",
        section,
        re.MULTILINE,
    )
    assert len(rows) >= 8, (
        f"module 2's mAP table yielded {len(rows)} rows, expected at least "
        "8; the row format may have changed"
    )
    available = {normalise(t): t for t in per_treatment.index}
    for column, stated in rows:
        key = normalise(column)
        matches = [v for k, v in available.items() if k.startswith(key)]
        assert len(matches) == 1, (
            f"module 2's table names '{column.strip()}', which matches "
            f"{len(matches)} treatments in the results file: {matches}"
        )
        actual = per_treatment[matches[0]]
        assert abs(float(stated) - actual) < 0.002, (
            f"module 2 states {column.strip()} at {stated} but the file "
            f"gives {actual:.3f}"
        )

    # The paired early/late advantage.
    wide = frame.pivot_table(
        index=["Metadata_treatment", "Metadata_Time"],
        columns="feature_set",
        values="mean_average_precision",
    ).dropna(subset=["hci", "single_marker"])
    treated = wide[~wide.index.get_level_values(0).isin({"DMSO"})]
    early = treated[treated.index.get_level_values(1) < 100]
    advantage = (early["hci"] - early["single_marker"]).mean()
    p_value = wilcoxon(
        early["hci"], early["single_marker"], alternative="greater"
    ).pvalue

    assert abs(advantage - 0.086) < 0.002, (
        f"module 2 states an early advantage of +0.086; recomputing from "
        f"the file gives {advantage:+.3f}"
    )
    assert p_value < 1e-4, (
        f"module 2 states p = 3.6e-05 early; recomputing gives {p_value:.2g}"
    )


def test_module_3_counts_agree_with_its_file_and_itself():
    """Module 3 said 5 wells in one place and 2 in another.

    "5 wells are seen only by SYTOX" sat two paragraphs above a table
    giving 25 wells for HCI and 27 for SYTOX, a difference of 2, and
    onset_timing.parquet gives 2. Both statements were on the same page.
    """
    import re

    import pandas as pd

    from utils.config import repo_root

    root = repo_root()
    path = root / "3.compare_sytox_to_CL" / "results" / "onset_timing.parquet"
    if not path.is_file():
        import pytest

        pytest.skip("the onset file has not been generated yet")

    frame = pd.read_parquet(path)
    only_sytox = int(
        (frame["onset_hci"].isna() & frame["onset_sytox"].notna()).sum()
    )
    hci_wells = int(frame["onset_hci"].notna().sum())
    sytox_wells = int(frame["onset_sytox"].notna().sum())

    # The file must be internally consistent before the prose is checked.
    assert sytox_wells - hci_wells == only_sytox, (
        "the onset file disagrees with itself about the asymmetry"
    )

    readme = (root / "3.compare_sytox_to_CL" / "README.md").read_text()
    stated = re.search(
        r"\*\*(\d+) wells are seen only by SYTOX", readme
    )
    assert stated, "module 3 should state how many wells only SYTOX saw"
    assert int(stated.group(1)) == only_sytox, (
        f"module 3 states {stated.group(1)} wells seen only by SYTOX but "
        f"the file gives {only_sytox}"
    )

    for label, count in (("HCI", hci_wells), ("SYTOX", sytox_wells)):
        assert f"| {label} | {count} wells |" in readme, (
            f"module 3's table should give {label} as {count} wells"
        )


def test_the_specification_sweep_table_matches_its_file():
    """The sweep is the table the headline claim is checked against.

    It survived every drift found in module 4, which is worth pinning
    rather than relying on.
    """
    import re

    import pandas as pd

    from utils.config import repo_root

    root = repo_root()
    path = (
        root / "4.predicting_cell_death_mode" / "results"
        / "specification_sweep.parquet"
    )
    if not path.is_file():
        import pytest

        pytest.skip("the sweep file has not been generated yet")

    frame = pd.read_parquet(path)
    gains = frame.pivot_table(
        index="class_set", columns="feature_set", values="gain_above_floor"
    )
    readme = (root / "4.predicting_cell_death_mode" / "README.md").read_text()

    for row_label, class_set in (
        ("all three", "all three"),
        ("pyroptosis / apoptosis", "pyro vs apop"),
        ("pyroptosis / control", "pyro vs control"),
        ("apoptosis / control", "apop vs control"),
    ):
        row = re.search(
            rf"^\| {re.escape(row_label)} \| ([+-][\d.]+) \| ([+-][\d.]+) \| "
            rf"([+-][\d.]+) \| \*{{0,2}}(<?[\d.]+)\*{{0,2}} \|",
            readme,
            re.MULTILINE,
        )
        assert row, f"the sweep table has no {row_label} row"
        hci = gains.loc[class_set, "hci"]
        sytox = gains.loc[class_set, "single_marker"]
        for name, stated, actual in (
            ("HCI", float(row.group(1)), hci),
            ("SYTOX", float(row.group(2)), sytox),
            # The difference is the row's headline and was uncaptured: the
            # regex took two columns where the table has three, so a wrong
            # difference passed. Found by mutating +0.092 to +0.192 and
            # watching this test stay green.
            ("difference", float(row.group(3)), hci - sytox),
        ):
            assert abs(stated - actual) < 0.002, (
                f"the sweep table states {row_label} {name} as {stated:+.3f} "
                f"but the file gives {actual:+.3f}"
            )

        # The p column was uncovered too: the regex stopped at the
        # difference. "<0.001" is a bound rather than a value, so it is
        # checked as one.
        actual_p = float(
            frame.loc[
                (frame["class_set"] == class_set)
                & (frame["feature_set"] == "single_marker"),
                "p_value",
            ].iloc[0]
        )
        stated_p = row.group(4)
        if stated_p.startswith("<"):
            bound = float(stated_p[1:])
            assert actual_p < bound, (
                f"the sweep table states {row_label} p as {stated_p} but "
                f"the file gives {actual_p:.6f}, which is not below it"
            )
        else:
            assert abs(float(stated_p) - actual_p) < 0.002, (
                f"the sweep table states {row_label} p as {stated_p} but "
                f"the file gives {actual_p:.4f}"
            )


def test_scripts_that_write_on_import_refuse_to_be_imported():
    """Importing one of these ran its analysis and overwrote its file.

    measure_floor_noise.py imported two_class_death_mode to reuse its data.
    That module does all its work at module level, writing its results
    file as it goes, so the import silently replaced a real 25-timepoint
    run with a 6-timepoint smoke run. The audit caught it, but only after
    the fact.

    Six scripts have that shape. Each now refuses the import rather than
    doing it quietly, and this test keeps them that way: any script
    calling write_results outside a function must carry the guard.
    """
    import ast

    from utils.config import repo_root

    unguarded = []
    for script in sorted(repo_root().glob("*/scripts/*.py")):
        source = script.read_text()
        tree = ast.parse(source)

        in_function = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                for child in ast.walk(node):
                    in_function.add(id(child))

        writes_at_module_level = any(
            isinstance(node, ast.Call)
            and id(node) not in in_function
            and getattr(node.func, "id", None) == "write_results"
            for node in ast.walk(tree)
        )
        if not writes_at_module_level:
            continue
        if '__name__ != "__main__"' not in source:
            unguarded.append(f"{script.parent.parent.name}/{script.name}")

    assert not unguarded, (
        "these scripts write their results file at module level, so "
        "importing one runs its analysis and overwrites that file. Each "
        "must refuse the import:\n  " + "\n  ".join(unguarded)
    )


def test_the_shared_scorer_matches_the_one_module_4_uses():
    """A scorer copied between scripts drifts between them.

    measure_floor_noise.py re-typed module 4's leave-one-well-out scorer
    instead of sharing it, dropped the seed argument build_model requires,
    and failed at the first call. The shared version lives in utils now.

    This checks it against a hand-computed case rather than against the
    copy it replaced, so the test does not inherit whatever the copy got
    wrong.
    """
    import numpy as np
    import pandas as pd

    from utils.metrics import leave_one_well_out_score

    # Two wells per class, one feature that separates them perfectly.
    frame = pd.DataFrame(
        {
            "Metadata_Well": ["A1", "A1", "B1", "B1", "C1", "C1", "D1", "D1"],
            "Metadata_death_mode": ["x", "x", "x", "x", "y", "y", "y", "y"],
            "signal": [0.0, 0.1, 0.05, 0.0, 5.0, 5.1, 4.9, 5.0],
        }
    )

    class _Threshold:
        def __init__(self, seed):
            self.seed = seed

        def fit(self, values, labels):
            self.split = float(np.mean(values))
            order = sorted(set(labels))
            self.low, self.high = order[0], order[-1]
            return self

        def predict(self, values):
            return np.array(
                [self.high if v[0] > self.split else self.low for v in values]
            )

    score = leave_one_well_out_score(frame, ["signal"], _Threshold, 0)
    assert score == 1.0, f"a perfectly separable case should score 1.0, got {score}"

    # The seed must reach the factory, which is the bug that prompted this.
    seen = []

    def _recording(seed):
        seen.append(seed)
        return _Threshold(seed)

    leave_one_well_out_score(frame, ["signal"], _recording, 7)
    assert seen and set(seen) == {7}, (
        f"the seed must be passed to the model factory, saw {set(seen)}"
    )


def test_every_stamped_script_can_redirect_its_output():
    """A smoke run must be able to avoid the published file.

    These scripts wrote one fixed path, so an exploratory run at coarse
    settings destroyed the published result. That happened twice in one
    session, both times while verifying something unrelated, and the audit
    reported it only on the next check.

    Every script that writes stamped results now takes --output. The flag
    must also be WIRED: an earlier version of this change added the
    argument to six parsers without connecting it to the write, which
    promises a protection that is not there.
    """
    from utils.config import repo_root

    missing_flag, unwired = [], []
    for script in sorted(repo_root().glob("*/scripts/*.py")):
        source = script.read_text()
        if "write_results(" not in source:
            continue
        name = f"{script.parent.parent.name}/{script.name}"
        if '"--output"' not in source:
            missing_flag.append(name)
        elif "resolve_output(" not in source and ".output" not in source:
            unwired.append(name)

    assert not missing_flag, (
        "these scripts write stamped results with no way to redirect "
        "them, so a smoke run overwrites the published file:\n  "
        + "\n  ".join(missing_flag)
    )
    assert not unwired, (
        "these scripts take --output but never use it, which promises a "
        "protection that is not there:\n  " + "\n  ".join(unwired)
    )


def test_the_readme_does_not_assert_the_retracted_bias_claim():
    """A heading is a claim, and this one outlived its correction.

    "Three block shuffles were inflating every gain figure" stood as a
    section heading for hours after the body beneath it had been rewritten
    to say the opposite: the floor estimate is unbiased and merely noisy.
    A reader skimming headings would have taken away the retracted claim.

    This is the fourth time in this repository that a correction landed in
    one place while the original survived in another, and the first three
    were caught by reading. Headings are checked here because they are
    what a skim reads.
    """
    from utils.config import repo_root

    root = repo_root()
    retracted = [
        "were inflating every gain",
        "underestimated the floor by",
        "systematic bias, not noise",
    ]

    offenders = []
    for path in [root / "README.md", *sorted(root.glob("*/README.md"))]:
        text = path.read_text()
        for line in text.splitlines():
            if not line.startswith("#"):
                continue
            for phrase in retracted:
                if phrase in line:
                    offenders.append(f"{path.parent.name or 'root'}: {line}")

    assert not offenders, (
        "these headings assert a claim the repository retracted: the "
        "grouping-floor estimate is unbiased and noisy, not biased low.\n  "
        + "\n  ".join(offenders)
    )


def test_the_one_compound_per_class_limit_is_recorded():
    """Each label is one compound, and that bounds every claim here.

    pyroptosis is nigericin+LPS at two doses, apoptosis is staurosporine
    at two doses, control is DMSO. Two doses of one compound are not two
    independent examples of a death mode, so the module's accuracies are
    strictly accuracy at telling three compounds apart.

    This went undocumented while the README accumulated sections on
    shuffle counts and floor estimates, which affect precision rather
    than meaning. The test fires if a label ever covers only one compound
    without the limitation being written down, and also if a second
    compound is added to a class and the warning is left standing.
    """
    from utils.config import repo_root
    from utils.labels import DEATH_MODE_LABELS

    compounds_per_label: dict[str, set[str]] = {}
    for treatment, label in DEATH_MODE_LABELS.items():
        # The compound is the treatment name without its dose.
        stem = "+".join(part.rsplit("_", 1)[0] for part in treatment.split("+"))
        compounds_per_label.setdefault(label, set()).add(stem)

    single = {k for k, v in compounds_per_label.items() if len(v) == 1}
    readme = (repo_root() / "4.predicting_cell_death_mode" / "README.md").read_text()
    recorded = "Each class is one compound" in readme

    if single:
        assert recorded, (
            "these labels cover only one compound each, so the module "
            f"cannot separate the signature from the compound: {sorted(single)}. "
            "That limit must be stated in module 4's README."
        )
    else:
        assert not recorded, (
            "every label now covers more than one compound, so the "
            "'Each class is one compound' section is stale and should go."
        )


def test_a_script_other_scripts_import_does_no_work_when_imported():
    """Six scripts import build_model from train_death_mode.py.

    That is safe only because train_death_mode keeps every statement under
    `if __name__ == "__main__"`. Add one line of module-level work to it
    and six importers silently start running it, which is the same fault
    that overwrote a results file earlier, in a shape the write-on-import
    test cannot see: that test looks for write_results, and a print or a
    fit would pass it.

    So the property is checked where it actually matters, on any script
    another script imports.
    """
    import ast

    from utils.config import repo_root

    scripts = sorted(repo_root().glob("*/scripts/*.py"))
    by_stem = {s.stem: s for s in scripts}

    # Which script modules are imported by another script.
    imported: set[str] = set()
    for script in scripts:
        tree = ast.parse(script.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module in by_stem:
                if node.module != script.stem:
                    imported.add(node.module)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in by_stem and alias.name != script.stem:
                        imported.add(alias.name)

    offenders = []
    for stem in sorted(imported):
        path = by_stem[stem]
        tree = ast.parse(path.read_text())
        for node in tree.body:
            if isinstance(
                node,
                (
                    ast.Import,
                    ast.ImportFrom,
                    ast.FunctionDef,
                    ast.AsyncFunctionDef,
                    ast.ClassDef,
                    ast.Assign,
                    ast.AnnAssign,
                ),
            ):
                continue
            if isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant):
                continue  # a docstring
            if isinstance(node, ast.Expr):
                call = node.value
                # sys.path.insert is the one statement a script needs to
                # reach utils, and it does no analysis.
                if isinstance(call, ast.Call) and "path" in ast.dump(call.func):
                    continue
            if isinstance(node, ast.If) and "__main__" in ast.dump(node.test):
                continue
            offenders.append(f"{stem}.py line {node.lineno}: {type(node).__name__}")

    assert not offenders, (
        "other scripts import these, so anything they do at module level "
        "runs once per importer. Move it under `if __name__ == "
        '"__main__":` or into utils:\n  ' + "\n  ".join(offenders)
    )


def test_the_audit_refuses_a_file_with_no_window_stamp(tmp_path):
    """An unstamped file must not pass as fine.

    The audit discovers files by globbing `*/results/*.parquet`, so it
    cannot miss one. The question is what it does with a file it cannot
    read a window from, which is what a parquet written by anything other
    than write_results looks like. Treating that as ok would let a hand-made
    or half-written file sit among audited results and look checked.
    """
    import importlib.util

    import pandas as pd

    from utils.config import repo_root

    spec = importlib.util.spec_from_file_location(
        "check_results", repo_root() / "check_results.py"
    )
    check_results = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(check_results)

    unstamped = tmp_path / "results" / "no_stamp.parquet"
    unstamped.parent.mkdir(parents=True)
    pd.DataFrame({"value": [1, 2, 3]}).to_parquet(unstamped)

    status, problems = check_results.describe(unstamped, (1, 99))

    assert status != "ok", (
        f"a file with no window stamp was reported as {status!r}; it "
        "cannot be checked, so it must not read as checked"
    )
    assert any("stamp" in p for p in problems), (
        f"the reason should name the missing stamp, got {problems}"
    )


def test_a_path_flag_is_honoured_everywhere_the_file_is_read():
    """One run must not read two different versions of the same input.

    reconcile_with_module4 takes --onsets, honoured where the main
    reconciliation reads it and ignored by the onset-spread report, which
    re-opened the canonical path directly. Pointing the flag at the
    leave-one-out onsets therefore produced one report built from two
    sources, with nothing saying so.

    The rule: when a flag's default names a parquet, that filename must
    appear exactly once in the script, as that default. A second mention
    is a read that bypasses the flag.
    """
    import re

    from utils.config import repo_root

    offenders = []
    for script in sorted(repo_root().glob("*/scripts/*.py")):
        source = script.read_text()
        defaults = re.findall(r'default="([^"]*/)?([a-z_0-9]+\.parquet)"', source)
        for _, filename in defaults:
            mentions = [
                source[: m.start()].count("\n") + 1
                for m in re.finditer(re.escape(filename), source)
            ]
            if len(mentions) > 1:
                extra = ", ".join(f"line {n}" for n in mentions[1:])
                offenders.append(f"{script.name}: {filename} again at {extra}")

    assert not offenders, (
        "these scripts name a results file that is also a flag's default, "
        "so that read bypasses the flag and one run can mix two "
        "sources:\n  " + "\n  ".join(offenders)
    )


def test_every_escape_from_the_shared_window_is_deliberate():
    """The window is opt-out, and each opt-out must be justified.

    load_profiles applies the analysis window by default, so no script has
    to remember to. The hazard is the other direction: apply_window=False
    reads the whole timelapse, and a script that does so quietly stops
    honouring the window the user set.

    Three do it for good reasons, named below. A fourth must be argued for
    here rather than appearing silently.
    """
    import re

    from utils.config import repo_root

    allowed = {
        "assess_photobleaching.py": "decides the window, so it must see every frame",
        "plot_photobleaching.py": "the figure shows the whole timelapse on purpose",
        "make_split.py": "splits wells, which do not depend on the window",
    }

    found = {}
    for script in sorted(repo_root().glob("*/scripts/*.py")):
        source = script.read_text()
        for match in re.finditer(r"apply_window\s*=\s*False", source):
            line = source[: match.start()].count("\n") + 1
            found.setdefault(script.name, []).append(line)

    unexpected = {k: v for k, v in found.items() if k not in allowed}
    assert not unexpected, (
        "these scripts read outside the shared analysis window without a "
        "recorded reason. If the reason is good, add it to this test's "
        f"allowed list and to the code: {unexpected}"
    )

    # And the justification must actually be written where the code is.
    undocumented = []
    for name in found:
        path = next(repo_root().glob(f"*/scripts/{name}"))
        if "apply_window=False" not in path.read_text().replace(" ", ""):
            continue
        source = path.read_text()
        for match in re.finditer(r"apply_window\s*=\s*False", source):
            before = source[: match.start()].rsplit("\n\n", 1)[-1]
            if "apply_window=False" not in before and "#" not in before:
                undocumented.append(f"{name} line {source[:match.start()].count(chr(10)) + 1}")

    assert not undocumented, (
        "these opt-outs have no comment saying why, so the next reader "
        f"cannot tell whether they are deliberate: {undocumented}"
    )


def test_the_hci_advantage_table_matches_its_file():
    """Module 2's headline numbers now have a file behind them.

    +0.086 and p = 3.6e-05 appear in two READMEs and came from a script
    that printed them and wrote nothing. Nothing audited them, and no test
    could compare them against a source, so a changed window would have
    left them stale with no way to notice.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    frame = read_results(
        repo_root() / "2.EDA" / "results" / "hci_advantage.parquet"
    )
    by_name = {row["comparison"]: row for _, row in frame.iterrows()}

    early = next(v for k, v in by_name.items() if k.startswith("early"))
    late = next(v for k, v in by_name.items() if k.startswith("late"))
    per_treatment = by_name["per-treatment means"]

    readme = (repo_root() / "2.EDA" / "README.md").read_text()
    row = re.search(
        r"\|\s*early, tp < 100\s*\|\s*\+?([\d.]+)\s*\|\s*([\d.e-]+)\s*\|\s*([\d.]+)\s*\|",
        readme,
    )
    assert row, "module 2's README no longer carries the early-window row"

    stated_mean, stated_p, stated_per_treatment = (float(g) for g in row.groups())
    assert abs(stated_mean - early["mean_advantage"]) < 0.001, (
        f"README says mean {stated_mean}, file says {early['mean_advantage']:.4f}"
    )
    assert abs(stated_p - early["p_value"]) < 1e-5, (
        f"README says p {stated_p}, file says {early['p_value']:.2g}"
    )
    assert abs(stated_per_treatment - per_treatment["p_value"]) < 0.001, (
        f"README says per-treatment p {stated_per_treatment}, "
        f"file says {per_treatment['p_value']:.4f}"
    )

    # The late row's p-value was uncovered: this regex stopped at the mean.
    # Found by perturbing every numeric cell of the table in turn and
    # watching which perturbations the suite failed to notice.
    late_row = re.search(
        r"\|\s*late, tp >= 100\s*\|\s*\+?([\d.]+)\s*\|\s*([\d.e-]+)\s*\|",
        readme,
    )
    assert late_row, "module 2's README no longer carries the late-window row"
    assert abs(float(late_row.group(1)) - late["mean_advantage"]) < 0.001, (
        f"README's late mean disagrees with {late['mean_advantage']:.4f}"
    )
    assert abs(float(late_row.group(2)) - late["p_value"]) < 0.005, (
        f"README says the late p is {late_row.group(2)}, file says "
        f"{late['p_value']:.4f}"
    )


def test_a_script_whose_numbers_are_quoted_writes_them_down():
    """A number in a README needs a file behind it, not just a print.

    test_hci_advantage.py printed module 2's headline advantage, +0.086 at
    p = 3.6e-05, and wrote nothing. Those figures sat in two READMEs with
    no file to check them against, so the pinning tests could not cover
    them and the audit could not see them. It writes a stamped file now.

    The rule here is narrower than "every script must write": a script
    that run_all.sh runs, in a module whose README quotes a signed effect
    size, has to produce something the audit can read.

    A JSON results file counts, but only since the audit learned to read
    them. When this test first ran it flagged assess_photobleaching and
    train_death_mode, and both did write: to unstamped JSON that the audit
    globbed right past. Accepting json.dump here would have hidden that.
    """
    import re

    from utils.config import repo_root

    pipeline = (repo_root() / "run_all.sh").read_text()
    offenders = []
    for script in sorted(repo_root().glob("*/scripts/*.py")):
        if script.name not in pipeline:
            continue
        source = script.read_text()
        writes = (
            "write_results(" in source
            or "write_json_results(" in source
            or "savefig" in source
        )
        if writes:
            continue
        readme = script.parent.parent / "README.md"
        if not readme.is_file():
            continue
        # A signed effect size, the shape of a quoted result.
        if re.search(r"\|\s*[+-]0\.\d{3}\s*\|", readme.read_text()):
            offenders.append(f"{script.parent.parent.name}/{script.name}")

    assert not offenders, (
        "these scripts run in the pipeline and write nothing, while their "
        "module's README quotes signed effect sizes, so nothing can check "
        "those numbers against a source:\n  " + "\n  ".join(offenders)
    )


def test_the_audit_globs_every_format_that_results_are_written_in():
    """A results file in a format the audit ignores is unchecked.

    The audit globbed parquet and png. Module 4's headline accuracies and
    module 1's photobleaching fits were JSON, so neither was ever read,
    and one of them carried no window stamp at all. The two most-quoted
    result sets here were the only unaudited ones.

    Rather than fix those two and wait for the next format, this compares
    what exists on disk against what the audit looks for. A csv, a txt or
    an svg appearing under results/ or figures/ fails here until the audit
    learns to read it or the test records why it need not.
    """
    import re

    from utils.config import repo_root

    root = repo_root()
    audit = (root / "check_results.py").read_text()
    globbed = {
        match.rsplit(".", 1)[-1]
        for match in re.findall(r'glob\("([^"]+)"\)', audit)
        if "." in match
    }

    on_disk = {
        path.suffix.lstrip(".")
        for folder in ("results", "figures")
        for path in root.glob(f"*/{folder}/*")
        if path.is_file() and path.suffix
    }

    # Formats that are inputs or scratch rather than results.
    not_results: set[str] = set()

    unchecked = on_disk - globbed - not_results
    assert not unchecked, (
        "these formats exist under results/ or figures/ and the audit "
        f"never looks at them: {sorted(unchecked)}. Either teach "
        "check_results.py to read them, or record here why they are not "
        "results."
    )


def test_utils_carries_no_function_nothing_calls():
    """An unused public helper in utils is a claim nobody checks.

    metadata_columns sat in data_loading.py unused. It was not harmful,
    but it looked like part of the interface while no caller exercised it,
    so nothing would have caught it breaking.

    Scoped to utils on purpose: a script's own helpers are private to it,
    and a test fixture exists to be unused by production code.
    """
    import ast

    from utils.config import repo_root

    root = repo_root()
    defined: dict[str, str] = {}
    for module in sorted((root / "utils").glob("*.py")):
        for node in ast.parse(module.read_text()).body:
            if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
                defined[node.name] = module.name

    searched = (
        list(root.glob("*/scripts/*.py"))
        + list(root.glob("*.py"))
        + list((root / "utils").glob("*.py"))
        + list((root / "tests").glob("*.py"))
    )
    unused = []
    for name, home in defined.items():
        uses = 0
        for path in searched:
            source = path.read_text()
            count = source.count(name)
            # Its own definition does not count as a use.
            if path.name == home:
                count -= source.count(f"def {name}")
            uses += count
        if uses == 0:
            unused.append(f"{home}: {name}")

    assert not unused, (
        "these public helpers in utils are never called, so they read as "
        "interface while nothing exercises them:\n  " + "\n  ".join(unused)
    )


def test_no_script_uses_a_name_it_never_defines():
    """An undefined name is a crash that static checking finds in a second.

    Threading --onsets through reconcile_with_module4 left a call reading
    `args` inside a function that never receives it. Every script parsed,
    every test passed, and the failure surfaced forty minutes into a full
    pipeline run as a NameError.

    The static test written for that very bug could not catch it: it looks
    for hardcoded paths, which is a different question from whether the
    code runs. This asks the question directly, with ruff's F821.

    F401, unused imports, rides along. Moving build_model into utils left
    three sklearn imports behind in train_death_mode, and switching to
    write_json_results left json imported in two scripts. Thirteen in all,
    most of them debris from this session's own refactors.

    Skipped when ruff is absent rather than failing, since it is a
    developer tool and not a dependency of the analysis.
    """
    import shutil
    import subprocess

    import pytest

    from utils.config import repo_root

    ruff = shutil.which("ruff")
    if ruff is None:
        pytest.skip("ruff is not installed; install it to get this check")

    finished = subprocess.run(
        [ruff, "check", "--select", "F821,F401", "--no-cache", "."],
        cwd=repo_root(),
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert finished.returncode == 0, (
        "ruff found an undefined name or an unused import. The first is "
        "a crash waiting for the line to run; the second is usually debris "
        f"left by a refactor:\n{finished.stdout}"
    )


def test_the_quoted_onset_lead_p_values_match_their_files():
    """Module 3's lead p-values are recomputed, not stored, so check them.

    The Wilcoxon over the HCI-minus-SYTOX lead is computed in
    onset_timing's main, printed, and never written down. That is
    defensible, unlike the held-out table that had no file at all: the
    lead column it is computed from IS stored, so the statistic is
    recomputable and the README can be pinned to a recomputation.

    This catches the README drifting from its data, which is what
    quoting an unstored number risks.
    """
    import re

    from scipy import stats

    from utils.config import repo_root
    from utils.results import read_results

    readme = (repo_root() / "3.compare_sytox_to_CL" / "README.md").read_text()

    for label, filename in (
        ("Euclidean", "onset_timing_euclidean.parquet"),
        ("cosine", "onset_timing.parquet"),
    ):
        path = repo_root() / "3.compare_sytox_to_CL" / "results" / filename
        if not path.is_file():
            continue
        frame = read_results(path)
        paired = frame.dropna(subset=["onset_hci", "onset_sytox"])
        if "Metadata_treatment" in paired:
            paired = paired[paired["Metadata_treatment"] != "DMSO"]
        if len(paired) < 6:
            continue
        p_value = stats.wilcoxon(paired["lead"], alternative="greater").pvalue

        row = next(
            (
                line
                for line in readme.splitlines()
                if line.strip().startswith(f"| {label}")
            ),
            None,
        )
        assert row is not None, (
            f"module 3's README has no {label} row, so its quoted lead "
            "p-value cannot be checked against the file"
        )
        match = re.search(r"p\s*=\s*([0-9.]+)", row)
        assert match, f"the {label} row quotes no p-value: {row}"
        quoted = float(match.group(1))
        assert abs(quoted - p_value) < 0.01, (
            f"module 3's README quotes p = {quoted} for the {label} lead "
            f"test, but {filename} gives {p_value:.3g}. One of the two "
            "moved without the other"
        )


def test_every_figure_a_plot_script_saves_carries_a_stamp():
    """A savefig without metadata produces a figure the audit cannot check.

    The audit reads a figure's stamp to tell whether it matches the window,
    came from a smoke run, or predates its own data. A figure saved without
    one is reported as unstamped, which is correct but only noticed after
    the fact. Checking the call sites means a new plot script cannot
    introduce one in the first place.
    """
    import ast

    from utils.config import repo_root

    for script in sorted(repo_root().glob("*/scripts/plot_*.py")):
        tree = ast.parse(script.read_text())
        saves = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and getattr(node.func, "attr", None) == "savefig"
        ]
        assert saves, (
            f"{script.name} is named plot_* but saves no figure, so either "
            "it is misnamed or its output is going somewhere unaudited"
        )
        for call in saves:
            keywords = {kw.arg for kw in call.keywords}
            assert "metadata" in keywords, (
                f"{script.name} line {call.lineno} calls savefig without "
                "metadata=, so the figure carries no stamp and the audit "
                "cannot tell whether it matches the window, came from a "
                "smoke run, or predates its data. Pass "
                "metadata=figure_stamp(...)"
            )


def test_the_held_out_table_matches_the_stored_numbers():
    """Module 4's held-out table is now backed by a file, so pin it.

    Those numbers were printed and discarded until this session, and the
    table in the README had drifted to an earlier code state's values
    while reading as current. Storing them closed the hole; this keeps it
    closed.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_json_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_results.json"
    )
    if not path.is_file():
        pytest.skip("module 4 has not been run")
    results = read_json_results(path)
    if not any(body.get("test_wells") for body in results.values()):
        pytest.skip("no held-out scores stored; re-run train_death_mode")

    readme = (
        repo_root() / "4.predicting_cell_death_mode" / "README.md"
    ).read_text()
    labels = {
        "hci": "HCI",
        "hci_and_single_marker": "HCI + SYTOX",
        "single_marker": "SYTOX",
        "shape": "shape",
    }
    for key, label in labels.items():
        stored = results[key].get("test_wells")
        if not stored:
            continue
        row = next(
            (
                line
                for line in readme.splitlines()
                if line.strip().startswith(f"| {label} |")
                and "of 5" in line
            ),
            None,
        )
        assert row is not None, (
            f"module 4's README has no held-out row for {label}, so its "
            "stored per-row accuracy is quoted nowhere"
        )
        quoted = float(re.findall(r"([0-9.]+)\s*\|", row)[-1])
        assert abs(quoted - stored["row_accuracy"]) < 0.002, (
            f"module 4's README quotes {quoted} per row for {label}, but "
            f"death_mode_results.json stores "
            f"{stored['row_accuracy']:.3f}. The table drifted from the file"
        )


def test_module_1_photobleaching_table_matches_its_file():
    """The table that justifies the proposed window was unpinned.

    Module 1's per-channel drift table is what the 1-69 window proposal
    rests on, and it is the evidence for the open question of whether to
    apply that cut at all. It matched its file when checked by hand; this
    is what keeps it matching.

    Hours are checked too, because they are a conversion the README does
    by hand at 10 minutes a timepoint and nothing else verifies.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_json_results

    path = (
        repo_root()
        / "1.assess_photobleaching_and_clean"
        / "results"
        / "photobleaching_summary.json"
    )
    if not path.is_file():
        pytest.skip("module 1 has not been run")
    rows = read_json_results(path)["photobleaching"]
    readme = (
        repo_root() / "1.assess_photobleaching_and_clean" / "README.md"
    ).read_text()

    labels = {"SYTOXGreen": "SYTOX Green"}
    for row in rows:
        label = labels.get(row["channel"], row["channel"])
        line = next(
            (
                text
                for text in readme.splitlines()
                if text.strip().startswith(f"| {label} |")
            ),
            None,
        )
        assert line is not None, (
            f"module 1's README has no row for {label}, so its drift "
            "figures are quoted nowhere"
        )
        numbers = [float(n) for n in re.findall(r"[0-9]+\.?[0-9]*", line)]
        onset = row["drift_onset_timepoint"]

        assert any(
            abs(n - abs(row["change_in_sd"])) < 0.01 for n in numbers
        ), (
            f"{label}: the README row quotes no value matching "
            f"{abs(row['change_in_sd']):.2f} SD of change"
        )
        assert any(abs(n - onset) < 0.5 for n in numbers), (
            f"{label}: the README row does not quote the onset timepoint "
            f"{onset}"
        )
        assert any(abs(n - row["r_squared"]) < 0.01 for n in numbers), (
            f"{label}: the README row does not quote the r-squared "
            f"{row['r_squared']:.2f}"
        )
        # 10 minutes a timepoint, from the imaging protocol.
        assert any(abs(n - onset * 10 / 60) < 0.1 for n in numbers), (
            f"{label}: the README row quotes no hour figure matching "
            f"timepoint {onset} at 10 minutes a frame "
            f"({onset * 10 / 60:.1f} h)"
        )


def test_the_window_69_table_matches_its_file():
    """The table arguing against the window cut is pinned too.

    Whether to apply the 1-69 window is the open decision in this repo,
    and this table is the evidence against it: HCI gains +0.044 inside the
    cut against +0.092 over the early window of the full run. A number
    that moves a decision is worth more than one that reports a result.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_window69.parquet"
    )
    if not path.is_file():
        pytest.skip("the window-69 re-run has not been done")
    frame = read_results(path)
    readme = (
        repo_root() / "1.assess_photobleaching_and_clean" / "README.md"
    ).read_text()

    labels = {
        "hci": "HCI",
        "hci_and_single_marker": "HCI + SYTOX",
        "shape": "shape",
        "single_marker": "SYTOX",
    }
    for key, label in labels.items():
        subset = frame[frame["feature_set"] == key]
        if subset.empty:
            continue
        accuracy = subset["balanced_accuracy"].mean()
        floor = subset["block_accuracy"].mean()
        line = next(
            (
                text
                for text in readme.splitlines()
                if text.strip().startswith(f"| {label} |")
            ),
            None,
        )
        assert line is not None, (
            f"module 1's README has no window-69 row for {label}"
        )
        numbers = [float(n) for n in re.findall(r"-?[0-9]+\.[0-9]+", line)]
        for name, value in (
            ("accuracy", accuracy),
            ("grouping floor", floor),
            ("gain", accuracy - floor),
        ):
            assert any(abs(n - value) < 0.002 for n in numbers), (
                f"{label}: the README's window-69 row does not quote the "
                f"{name} {value:+.3f} that death_mode_window69.parquet "
                f"gives. The row reads: {line.strip()}"
            )


def test_module_3_onset_summary_matches_its_file():
    """The earliest and median onset table, including its hours.

    This is the table a reader meets first in module 3, and it is the one
    that makes SYTOX look faster: SYTOX fires earliest and reaches its
    median sooner. Keeping it pinned matters precisely because it cuts
    against the repo's own hypothesis.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root() / "3.compare_sytox_to_CL" / "results" / "onset_timing.parquet"
    )
    if not path.is_file():
        pytest.skip("module 3 has not been run")
    frame = read_results(path)
    treated = frame[frame["Metadata_treatment"] != "DMSO"]
    readme = (repo_root() / "3.compare_sytox_to_CL" / "README.md").read_text()

    for column, label in (("onset_hci", "HCI"), ("onset_sytox", "SYTOX")):
        onsets = treated[column].dropna()
        if onsets.empty:
            continue
        line = next(
            (
                text
                for text in readme.splitlines()
                if text.strip().startswith(f"| {label} |") and "tp " in text
            ),
            None,
        )
        assert line is not None, (
            f"module 3's README has no onset summary row for {label}"
        )
        numbers = [float(n) for n in re.findall(r"[0-9]+\.?[0-9]*", line)]
        for name, timepoint in (
            ("earliest", float(onsets.min())),
            ("median", float(onsets.median())),
        ):
            assert any(abs(n - timepoint) < 0.5 for n in numbers), (
                f"{label}: the README does not quote the {name} onset "
                f"timepoint {timepoint:.0f}. The row reads: {line.strip()}"
            )
            # Compare against the rounded figure the README should carry,
            # not with a loose tolerance. At 0.1 the SYTOX earliest cell
            # was uncovered: tp 2 is 0.333 h, so a wrong 0.4 sat 0.067
            # away and passed. Small hour values need an exact match on
            # the rounding, which is what a reader sees anyway.
            hours = round(timepoint * 10 / 60, 1)
            assert any(abs(n - hours) < 0.001 for n in numbers), (
                f"{label}: the README does not quote the {name} onset in "
                f"hours ({hours:.1f} h at ten minutes a timepoint). The "
                f"row reads: {line.strip()}"
            )


def test_the_main_readme_position_table_matches_its_file():
    """The confound table in the top-level README was unpinned.

    test_the_pooled_table_matches_its_file covers module 4's own copy of
    the plate-position numbers. The top-level README carries a different
    cut of the same file, and nothing checked it: mutating 0.583 to 0.483
    left every test green.

    That is the hazard of one file being quoted in two places. The second
    copy looks covered because the first one is.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "plate_position.parquet"
    )
    if not path.is_file():
        pytest.skip("the plate-position file has not been generated yet")
    by_check = read_results(path).set_index("check")
    readme = (repo_root() / "README.md").read_text()

    rows = (
        ("real", "block_shuffle_hci", "accuracy"),
        (
            "moved between treatments, replicate blocks kept",
            "block_shuffle_hci",
            "grouping_floor",
        ),
        (
            "plate row and column alone, no image features",
            "position_only",
            "accuracy",
        ),
    )
    for label, check, column in rows:
        assert check in by_check.index, (
            f"plate_position.parquet has no {check} row, which the main "
            f"README quotes as '{label}'"
        )
        actual = float(by_check.loc[check, column])
        match = re.search(
            rf"^\| {re.escape(label)} \| ([\d.]+) \|", readme, re.MULTILINE
        )
        assert match, f"the main README has no position row for '{label}'"
        stated = float(match.group(1))
        assert abs(stated - actual) < 0.002, (
            f"the main README states {stated:.3f} for '{label}' but "
            f"plate_position.parquet gives {actual:.3f}"
        )

    # Check the sentence, not the file. An earlier version of this asked
    # only whether "+0.109" appeared anywhere in the README, and it appears
    # three times, so changing the one that matters left the test green.
    # The per-well shuffle row is borrowed from another analysis:
    # test_plate_position.py computes only the block shuffle. It is pinned
    # to its real source so the borrowing cannot drift unnoticed, which is
    # how it came to read 0.29 against a file giving 0.294.
    over_time = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_over_time.parquet"
    )
    if over_time.is_file():
        frame = read_results(over_time)
        early_null = float(
            frame[frame["Metadata_Time"] < 100]["null_accuracy"].mean()
        )
        shuffle_row = re.search(
            r"^\| shuffled per well, blocks broken \| ([\d.]+) \|",
            readme,
            re.MULTILINE,
        )
        assert shuffle_row, (
            "the main README has no per-well shuffle row in the position "
            "table"
        )
        stated_null = float(shuffle_row.group(1))
        assert abs(stated_null - early_null) < 0.002, (
            f"the main README states {stated_null} for the per-well "
            f"shuffle, but the early-window null pooled over the feature "
            f"sets in death_mode_over_time.parquet is {early_null:.4f}"
        )

    gain = float(by_check.loc["block_shuffle_hci", "gain_above_floor"])
    sentence = re.search(r"real labels add \*\*([+-][\d.]+)\*\*", readme)
    assert sentence, (
        "the main README no longer carries the sentence telling the reader "
        "to quote the gain rather than the accuracy"
    )
    stated_gain = float(sentence.group(1))
    assert abs(stated_gain - gain) < 0.002, (
        f"the main README says the real labels add {stated_gain:+.3f}, but "
        f"plate_position.parquet gives {gain:+.3f}"
    )


def test_the_early_late_table_matches_its_file_in_both_readmes():
    """The most-quoted table in the repo was covered by nothing.

    test_the_readme_table_matches_the_file_that_produced_it reads like it
    guards this, and does not: it scopes to the "Real | Grouping floor |
    Gain | p" table further down. Perturbing every cell of this one found
    all seven uncovered, in the table whose numbers the top-level summary
    leads with.

    The table appears in two READMEs with different row labels and a
    different header, so both copies are checked here. One file quoted in
    two places is how the plate-position row drifted, and this is the same
    shape with more readers.
    """
    import re

    from utils.config import repo_root
    from utils.results import describe_path, read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_over_time.parquet"
    )
    if not path.is_file():
        pytest.skip("the headline results file has not been generated yet")
    frame = read_results(path)

    # Row label to feature set, per README. The labels differ between them.
    copies = (
        (
            repo_root() / "4.predicting_cell_death_mode" / "README.md",
            {"HCI": "hci", "SYTOX": "single_marker", "shape only": "shape"},
        ),
        (
            repo_root() / "README.md",
            {
                "HCI": "hci",
                "HCI + SYTOX": "hci_and_single_marker",
                "SYTOX": "single_marker",
                "shape only": "shape",
            },
        ),
    )
    for readme_path, labels in copies:
        # Both files are called README.md, so name the copy by its
        # directory or the failure cannot say which one drifted.
        where = describe_path(readme_path)
        readme = readme_path.read_text()
        start = readme.find("| Feature set | Early")
        assert start != -1, (
            f"{where} no longer carries the early/late table"
        )
        section = readme[start : start + 700]

        for label, feature_set in labels.items():
            subset = frame[frame["feature_set"] == feature_set]
            assert not subset.empty, (
                f"death_mode_over_time.parquet has no {feature_set} rows, "
                f"which {where} quotes as '{label}'"
            )
            row = re.search(
                rf"^\| {re.escape(label)} \| ([\d.]+) \| ([\d.]+) \| "
                rf"tp (\d+) \|",
                section,
                re.MULTILINE,
            )
            assert row, (
                f"{where} has no early/late row for '{label}'"
            )
            early = subset[subset["Metadata_Time"] < 100][
                "balanced_accuracy"
            ].mean()
            late = subset[subset["Metadata_Time"] >= 100][
                "balanced_accuracy"
            ].mean()
            reached = subset[subset["balanced_accuracy"] >= 0.8][
                "Metadata_Time"
            ]
            for name, stated, actual in (
                ("early mean", float(row.group(1)), early),
                ("late mean", float(row.group(2)), late),
            ):
                assert abs(stated - actual) < 0.002, (
                    f"{where}: '{label}' states a {name} of "
                    f"{stated:.3f} but the file gives {actual:.3f}"
                )
            assert not reached.empty, (
                f"{where} quotes a first-reaches-0.8 timepoint "
                f"for '{label}', but the file never reaches 0.8"
            )
            assert int(row.group(3)) == int(reached.min()), (
                f"{where}: '{label}' says 0.8 is first reached "
                f"at tp {row.group(3)}, the file says tp "
                f"{int(reached.min())}"
            )

        # The null row carries one value and no onset.
        null_row = re.search(
            r"^\| shuffled (?:labels \(null\)|null) \| ([\d.]+) \|",
            section,
            re.MULTILINE,
        )
        assert null_row, (
            f"{where} has no shuffled-null row in the "
            "early/late table"
        )
        early_null = frame[frame["Metadata_Time"] < 100][
            "null_accuracy"
        ].mean()
        assert abs(float(null_row.group(1)) - early_null) < 0.002, (
            f"{where} states a shuffled null of "
            f"{null_row.group(1)} but the early-window null pooled over "
            f"the feature sets is {early_null:.4f}"
        )


def test_the_per_class_recall_table_matches_its_file():
    """It was stale: step-8 numbers above a step-4 file.

    The table read 0.800, 0.767 and 0.200 while per_class_recall.parquet
    gives 0.750, 0.717 and 0.275, and the prose said "a time step of 8"
    where the file's settings say 4. Both the numbers and the sampling
    they were taken at had moved.

    The mean is computed the way the script computes it, timepoints up to
    early_until as recorded in the file's own settings rather than a 40
    written in here, so a changed window cannot leave the test comparing
    against the wrong span.
    """
    import json
    import re

    import pandas as pd

    from utils.config import repo_root

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "per_class_recall.parquet"
    )
    if not path.is_file():
        pytest.skip("per-class recall has not been run")
    frame = pd.read_parquet(path)
    settings = json.loads(frame["Meta_settings"].iloc[0])
    cutoff = settings["early_until"]
    means = (
        frame[frame["Metadata_Time"] <= cutoff].groupby("label")["recall"].mean()
    )
    readme = (repo_root() / "README.md").read_text()

    for label in ("apoptosis", "pyroptosis", "control"):
        assert label in means.index, (
            f"per_class_recall.parquet has no {label} rows"
        )
        row = re.search(
            rf"^\| \*{{0,2}}{label}\*{{0,2}} \| \*{{0,2}}([\d.]+)\*{{0,2}} \|",
            readme,
            re.MULTILINE,
        )
        assert row, f"the main README has no recall row for {label}"
        stated = float(row.group(1))
        assert abs(stated - means[label]) < 0.002, (
            f"the main README states a mean recall of {stated} for "
            f"{label}, but per_class_recall.parquet gives "
            f"{means[label]:.3f}"
        )

    # Read the step out of this table's own sentence. Asking whether
    # "time step of 4" appears anywhere in the README passes on two other
    # sentences that happen to say it, which is the third time in this
    # session that a substring-anywhere assertion has guarded nothing.
    step = settings["time_step"]
    sentence = re.search(r"Sampled at a time step of (\d+)", readme)
    assert sentence, (
        "the main README no longer says what sampling the per-class recall "
        "table was taken at"
    )
    assert int(sentence.group(1)) == step, (
        f"per_class_recall.parquet was produced at a time step of {step}, "
        f"but the recall table says {sentence.group(1)}"
    )


def test_the_channel_contribution_table_matches_its_file():
    """Its p-value column was uncovered, as every p column has been."""
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "channel_contribution.parquet"
    )
    if not path.is_file():
        pytest.skip("channel contribution has not been run")
    frame = read_results(path).set_index("channel")
    readme = (repo_root() / "README.md").read_text()

    labels = {
        "CL488": "CL488",
        "CL640": "CL640",
        "NucleoLive": "NucleoLive",
        "SYTOX": "SYTOX",
        "shape": "shape",
        "HCI (all three)": "HCI, all three",
    }
    for key, label in labels.items():
        assert key in frame.index, (
            f"channel_contribution.parquet has no {key} row"
        )
        row = re.search(
            rf"^\| \*{{0,2}}{re.escape(label)}\*{{0,2}} \| (\d+) \| "
            rf"\*{{0,2}}([+-][\d.]+)\*{{0,2}} \| \*{{0,2}}([\d.]+)\*{{0,2}} \|",
            readme,
            re.MULTILINE,
        )
        assert row, f"the main README has no channel row for '{label}'"
        for name, stated, actual in (
            ("feature count", int(row.group(1)), frame.loc[key, "n_features"]),
            ("gain", float(row.group(2)), frame.loc[key, "gain_above_floor"]),
            ("p", float(row.group(3)), frame.loc[key, "p_value"]),
        ):
            assert abs(stated - actual) < 0.002, (
                f"the channel table states a {name} of {stated} for "
                f"'{label}' but the file gives {actual}"
            )


def test_the_two_class_table_matches_its_file():
    """Twelve values, none of them checked until now."""
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "two_class_death_mode.parquet"
    )
    if not path.is_file():
        pytest.skip("the two-class run has not been done")
    frame = read_results(path)
    readme = (
        repo_root() / "4.predicting_cell_death_mode" / "README.md"
    ).read_text()

    for is_early, window in ((True, "early, tp<100"), (False, "late, tp>=100")):
        for key, label in (("hci", "HCI"), ("single_marker", "SYTOX")):
            subset = frame[(frame["early"] == is_early) & (frame["set"] == key)]
            assert not subset.empty, (
                f"two_class_death_mode.parquet has no {window} rows for {key}"
            )
            row = re.search(
                rf"^\| {re.escape(window)} \| {label} \| ([\d.]+) \| "
                rf"([\d.]+) \| \*{{0,2}}([+-][\d.]+)\*{{0,2}} \|",
                readme,
                re.MULTILINE,
            )
            assert row, (
                f"module 4's README has no two-class row for {window} "
                f"{label}"
            )
            for name, stated, actual in (
                ("accuracy", float(row.group(1)), subset["acc"].mean()),
                ("floor", float(row.group(2)), subset["floor"].mean()),
                ("gain", float(row.group(3)), subset["gain"].mean()),
            ):
                assert abs(stated - actual) < 0.002, (
                    f"the two-class table states a {name} of {stated:.3f} "
                    f"for {window} {label} but the file gives {actual:.3f}"
                )


def test_the_forced_two_way_call_table_matches_its_file():
    """The table behind the MCC950-is-backwards argument.

    This one carries an argument rather than a result: the forced
    pyroptosis-or-apoptosis call puts UM5856 + MCC950 in the pyroptosis
    bucket at full agreement, which an NLRP3 inhibitor should not do, and
    the section uses that to show agreement measures stability rather than
    correctness. A wrong agreement figure there weakens a real point.

    Two were wrong when this was written: UM5856 3 was quoted at 100% when
    the file says 91.7%, and SYTOX's UM5856 3 + MCC950 at 58% when the
    file says 83.3%. The calls themselves, and the UNSTABLE flag at the
    script's 0.9 threshold, were right.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "held_out_specification.parquet"
    )
    if not path.is_file():
        pytest.skip("the forced-call check has not been run")
    frame = read_results(path)
    hci = frame[frame["feature_set"] == "hci"].set_index("compound")
    readme = (
        repo_root() / "4.predicting_cell_death_mode" / "README.md"
    ).read_text()

    labels = {
        "UM5856_10": "UM5856 10",
        "UM5856_10+MCC950_10": "UM5856 10 + MCC950 10",
        "UM5856_3": "UM5856 3",
    }
    for key, label in labels.items():
        assert key in hci.index, (
            f"held_out_specification.parquet has no hci row for {key}"
        )
        row = re.search(
            rf"^\| \*{{0,2}}{re.escape(label)}\*{{0,2}} \| "
            rf"\*{{0,2}}(\w+)\*{{0,2}} \| \*{{0,2}}(\d+)%\*{{0,2}} \|",
            readme,
            re.MULTILINE,
        )
        assert row, f"module 4's README has no forced-call row for '{label}'"
        assert row.group(1) == hci.loc[key, "call"], (
            f"the forced-call table says '{label}' is called "
            f"{row.group(1)}, the file says {hci.loc[key, 'call']}"
        )
        stated = int(row.group(2))
        actual = round(float(hci.loc[key, "agreement"]) * 100)
        assert stated == actual, (
            f"the forced-call table states {stated}% agreement for "
            f"'{label}' but the file gives {actual}%"
        )

    # The SYTOX sentence beneath the table, scoped to the sentence rather
    # than the file, which is the mistake three earlier assertions made.
    sytox = frame[frame["feature_set"] == "single_marker"].set_index("compound")
    key = "UM5856_3+MCC950_10"
    if key in sytox.index:
        # \s+ rather than a space: the sentence wraps between "at" and the
        # percentage, so a literal space never matched and this assertion
        # was dead. It was never exercised because the row check above it
        # failed first.
        sentence = re.search(
            r"calls UM5856 3 \+ MCC950 (\w+)\s+at\s+(\d+)%\s+agreement",
            readme,
        )
        assert sentence, (
            "module 4's README no longer carries the SYTOX forced-call "
            "sentence"
        )
        assert sentence.group(1) == sytox.loc[key, "call"], (
            f"the SYTOX sentence says {sentence.group(1)}, the file says "
            f"{sytox.loc[key, 'call']}"
        )
        actual = round(float(sytox.loc[key, "agreement"]) * 100)
        assert int(sentence.group(2)) == actual, (
            f"the SYTOX sentence states {sentence.group(2)}% agreement but "
            f"the file gives {actual}%"
        )


def test_the_early_gain_above_floor_table_matches_its_file():
    """Thirteen cells, every one of them uncovered until now.

    This is the table the floor-corrected claim rests on: HCI gains +0.092
    above its own grouping floor early, SYTOX sits 0.054 BELOW its floor,
    and the +0.146 difference quoted beneath it is those two subtracted.
    It is also the table whose sweep I ran against a red suite and read as
    fully covered, when in fact nothing touched it.

    The p-values are recomputed the way the module computes them, a
    one-sided Wilcoxon over the per-timepoint differences, rather than
    being taken on trust.
    """
    import re

    from scipy import stats

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_over_time.parquet"
    )
    if not path.is_file():
        pytest.skip("the headline results file has not been generated yet")
    frame = read_results(path)
    early = frame[frame["Metadata_Time"] < 100]
    readme = (repo_root() / "README.md").read_text()

    start = readme.find(
        "| Feature set | Real | Grouping floor | Gain | Above floor | p |"
    )
    assert start != -1, (
        "the main README no longer carries the early gain-above-floor table"
    )
    section = readme[start : start + 600]

    labels = {
        "HCI": "hci",
        "HCI + SYTOX": "hci_and_single_marker",
        "shape": "shape",
        "SYTOX": "single_marker",
    }
    for label, feature_set in labels.items():
        subset = early[early["feature_set"] == feature_set]
        assert not subset.empty, (
            f"death_mode_over_time.parquet has no early {feature_set} rows"
        )
        row = re.search(
            rf"^\| {re.escape(label)} \| ([\d.]+) \| ([\d.]+) \| "
            rf"\*{{0,2}}([+-][\d.]+)\*{{0,2}} \| (\d+)%[^|]*\| ([\d.]+) \|",
            section,
            re.MULTILINE,
        )
        assert row, (
            f"the early gain table has no row for '{label}'"
        )
        real = subset["balanced_accuracy"].mean()
        floor = subset["block_accuracy"].mean()
        difference = subset["balanced_accuracy"] - subset["block_accuracy"]
        p_value = stats.wilcoxon(difference, alternative="greater").pvalue

        for name, stated, actual, tolerance in (
            ("accuracy", float(row.group(1)), real, 0.002),
            ("floor", float(row.group(2)), floor, 0.002),
            ("gain", float(row.group(3)), real - floor, 0.002),
            (
                "share above floor",
                float(row.group(4)) / 100,
                float((difference > 0).mean()),
                0.01,
            ),
            ("p", float(row.group(5)), float(p_value), 0.005),
        ):
            assert abs(stated - actual) < tolerance, (
                f"the early gain table states a {name} of {stated} for "
                f"'{label}' but the file gives {actual:.4f}"
            )


def test_the_held_out_compound_probabilities_match_their_file():
    """Every row of the held-out table, read FROM the table.

    This test used to carry a dict of the four UM5856 compounds against a
    table of six rows, and the two it left out were stale by seven numbers:
    flagellin at 0.80/0.81 and 0.67/0.60 against 0.85/0.84 and 0.70/0.65,
    thapsigargin at 0.75 and 0.66 against 0.73 and 0.68. I corrected the
    rows the dict named and left the rest, in one table, in one sitting,
    while cataloguing this exact failure mode elsewhere.

    So the rows come from the table now. A row naming two doses, as
    flagellin does with 'control 0.85 / 0.84', is read as both rather than
    skipped, because skipping is what produced the staleness.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_json_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_results.json"
    )
    if not path.is_file():
        pytest.skip("module 4 has not been run")
    results = read_json_results(path)
    readme = (
        repo_root() / "4.predicting_cell_death_mode" / "README.md"
    ).read_text()

    start = readme.find("| Compound | HCI call | SYTOX call |")
    assert start != -1, (
        "module 4's README no longer carries the held-out probability table"
    )
    section = readme[start : start + 600]
    rows = re.findall(
        r"^\| ([A-Za-z][^|]*?) \| (\w+) ([\d. /]+) \| (\w+) ([\d. /]+) \|",
        section,
        re.MULTILINE,
    )
    assert len(rows) >= 6, (
        f"the held-out table yielded {len(rows)} rows, expected at least 6"
    )

    def compounds_named(label):
        """'Flagellin 1 / 0.1 uM' names Flagellin_1 and Flagellin_0.1."""
        label = label.replace("uM", "").replace("\u00b5M", "").strip()
        label = label.replace(" + ", "+")
        head, _, tail = label.partition(" ")
        doses = [d.strip() for d in tail.split("/") if d.strip()]
        if not doses:
            return [head]
        return [f"{head}_{dose}" for dose in doses]

    checked = 0
    for label, hci_call, hci_values, sytox_call, sytox_values in rows:
        names = compounds_named(label)
        stated = {
            "hci": (hci_call, [v.strip() for v in hci_values.split("/")]),
            "single_marker": (
                sytox_call,
                [v.strip() for v in sytox_values.split("/")],
            ),
        }
        for feature_set, (call, values) in stated.items():
            predictions = results[feature_set].get("held_out_predictions")
            if not predictions:
                continue
            assert len(values) == len(names), (
                f"'{label.strip()}' names {len(names)} compounds but gives "
                f"{len(values)} {feature_set} probabilities"
            )
            known = set()
            for row in predictions.values():
                known.update(row)
            for compound, value in zip(names, values):
                # The table writes 'UM5856 10 + MCC950' where the file says
                # 'UM5856_10+MCC950_10': the display name drops the second
                # compound's dose. Take an exact key when there is one, and
                # otherwise a prefix match that is unique, so the shortened
                # label cannot quietly resolve to the wrong row.
                if compound not in known:
                    candidates = sorted(
                        k for k in known if k.startswith(compound)
                    )
                    assert len(candidates) == 1, (
                        f"the table names '{label.strip()}', which resolves "
                        f"to {compound!r} and matches {len(candidates)} "
                        f"compounds in the file: {candidates}"
                    )
                    compound = candidates[0]
                probabilities = {
                    name: row[compound]
                    for name, row in predictions.items()
                    if compound in row
                }
                assert probabilities, (
                    f"the table names '{label.strip()}', but "
                    f"death_mode_results.json has no {feature_set} "
                    f"prediction for {compound}"
                )
                top = max(probabilities, key=probabilities.get)
                assert call == top, (
                    f"'{compound}' is reported as a {feature_set} {call} "
                    f"call, but the file's highest probability is {top}"
                )
                # Half a display unit, not slightly less: flagellin 0.1
                # sits at 0.845, exactly on the boundary, and a correctly
                # rounded 0.84 must not read as a mismatch.
                decimals = len(value.partition(".")[2]) or 2
                allowed = 0.5 * 10**-decimals + 1e-9
                assert abs(float(value) - probabilities[top]) <= allowed, (
                    f"'{compound}' is reported with a {feature_set} "
                    f"probability of {value}, but the file gives "
                    f"{probabilities[top]:.4f}"
                )
                checked += 1
    # Fourteen: four single-dose UM5856 rows and one thapsigargin row give
    # five probabilities per feature set, and flagellin's two doses give
    # two more, so seven each across HCI and SYTOX. I first wrote sixteen
    # here and the guard caught the arithmetic, which is the whole reason
    # for stating a floor rather than trusting the loop to have run.
    assert checked == 14, (
        f"{checked} probabilities were checked; the held-out table should "
        "yield 14, so a row or a dose is being skipped or double-counted"
    )


def test_the_intensity_tables_match_their_files():
    """The last two tables with no pin, and they carry a real finding.

    CL640's 39 intensity features gain +0.217 above their own floor while
    all 455 CL640 features gain +0.100 and all four channels pooled gain
    nothing. SYTOX intensity sits 0.270 BELOW its floor at every timepoint
    measured. Those are the strongest per-channel statements in the repo
    and nothing was checking them.

    Both files share a shape, so one test covers both. The family table
    quotes no floor column and the channel table does, which is why the
    floor is checked only where it appears.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    readme = (repo_root() / "README.md").read_text()
    results = repo_root() / "4.predicting_cell_death_mode" / "results"

    cases = (
        (
            "feature_family_contribution.parquet",
            "| Family | features | gain | p |",
            {
                "Intensity": "Intensity",
                "Texture": "Texture",
                "Granularity": "Granularity",
                "RadialDistribution": "RadialDistribution",
                "CL640, all": "CL640, all",
            },
            False,
        ),
        (
            "intensity_across_channels.parquet",
            "| Intensity features of | n | floor | gain | above floor at | p |",
            {
                "CL488 Intensity": "CL488",
                "CL640 Intensity": "CL640",
                "NucleoLive Intensity": "NucleoLive",
                "SYTOX Intensity": "SYTOX",
                "all four Intensity": "all four pooled",
            },
            True,
        ),
    )
    for filename, header, labels, has_floor in cases:
        path = results / filename
        if not path.is_file():
            continue
        frame = read_results(path).set_index("family")
        start = readme.find(header)
        assert start != -1, (
            f"the main README no longer carries the table headed {header!r}"
        )
        section = readme[start : start + 700]

        for key, label in labels.items():
            assert key in frame.index, f"{filename} has no {key} row"
            row_pattern = (
                rf"^\| \*{{0,2}}{re.escape(label)}\*{{0,2}} \| (\d+) \| "
                rf"([\d.]+) \| \*{{0,2}}([+-][\d.]+)\*{{0,2}} \| "
                rf"\*{{0,2}}(\d+)%\*{{0,2}} \| \*{{0,2}}([\d.]+)\*{{0,2}} \|"
                if has_floor
                else rf"^\| \*{{0,2}}{re.escape(label)}\*{{0,2}} \| (\d+) \| "
                rf"\*{{0,2}}([+-][\d.]+)\*{{0,2}} \| "
                rf"\*{{0,2}}([\d.]+)\*{{0,2}} \|"
            )
            row = re.search(row_pattern, section, re.MULTILINE)
            assert row, (
                f"the table headed {header!r} has no row for '{label}'"
            )
            if has_floor:
                checks = (
                    ("feature count", int(row.group(1)),
                     frame.loc[key, "n_features"], 0.5),
                    ("floor", float(row.group(2)),
                     frame.loc[key, "grouping_floor"], 0.002),
                    ("gain", float(row.group(3)),
                     frame.loc[key, "gain_above_floor"], 0.002),
                    ("share above floor", float(row.group(4)) / 100,
                     frame.loc[key, "fraction_above_floor"], 0.01),
                    ("p", float(row.group(5)),
                     frame.loc[key, "p_value"], 0.002),
                )
            else:
                checks = (
                    ("feature count", int(row.group(1)),
                     frame.loc[key, "n_features"], 0.5),
                    ("gain", float(row.group(2)),
                     frame.loc[key, "gain_above_floor"], 0.002),
                    ("p", float(row.group(3)),
                     frame.loc[key, "p_value"], 0.002),
                )
            for name, stated, actual, tolerance in checks:
                assert abs(stated - float(actual)) < tolerance, (
                    f"the table headed {header!r} states a {name} of "
                    f"{stated} for '{label}' but {filename} gives {actual}"
                )


def test_every_timing_claim_converts_with_the_configured_interval():
    """The hours table, checked against the repo's own conversion.

    Nine rows, all uncovered before this. They are the table a reader uses
    to turn every timepoint in the repo into real time, and the interval
    behind them is the one thing upstream got wrong: its README said about
    11 minutes over 20 hours, the acquisition protocol says 10 minutes over
    288 frames, which is 48.

    The conversion comes from config.hours, which reads
    time.minutes_per_timepoint behind its confirmed flag. Writing 10/60
    in here instead would make the test assume the number it exists to
    check, and would pass happily if the config were changed underneath it.
    """
    import re

    from utils.config import load_config, repo_root

    config = load_config()
    if config.minutes_per_timepoint is None:
        pytest.skip("the imaging interval is not marked confirmed")

    readme = (repo_root() / "README.md").read_text()
    start = readme.find("| Claim | timepoints | hours |")
    assert start != -1, (
        "the main README no longer carries the timing conversion table"
    )
    section = readme[start : start + 700]

    rows = re.findall(
        r"^\| ([^|]+?) \| \*{0,2}(?:\d+-)?(\d+)\*{0,2} \| "
        r"\*{0,2}([\d.]+)\*{0,2} \|",
        section,
        re.MULTILINE,
    )
    assert len(rows) >= 9, (
        f"the timing table has {len(rows)} readable rows, expected at "
        "least 9; the row format may have changed"
    )
    for claim, timepoints, stated_hours in rows:
        expected = config.hours(int(timepoints))
        assert expected is not None
        assert abs(float(stated_hours) - expected) < 0.051, (
            f"'{claim.strip()}' is given as {stated_hours} h for "
            f"{timepoints} timepoints, but at "
            f"{config.minutes_per_timepoint:g} minutes a timepoint that is "
            f"{expected:.1f} h"
        )


def test_the_quoted_accuracy_milestones_match_the_curve():
    """The timepoints in the timing table, not just their conversion.

    The test above checks that each row's hours match its timepoints, which
    is internal consistency: a row reading '60 | 10.0' would satisfy it
    while being wrong about the data. These three rows are derivable from
    the per-timepoint curve, so they are checked against it.

    The threshold is the one the module reports at,
    report_when_each_set_reaches(results, 0.8), and the lead is the
    difference between the two milestones rather than a separate number.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_over_time.parquet"
    )
    if not path.is_file():
        pytest.skip("module 4 has not been run")
    frame = read_results(path)
    readme = (repo_root() / "README.md").read_text()

    milestones = {}
    for feature_set, label in (("hci", "HCI"), ("single_marker", "SYTOX")):
        curve = frame[frame["feature_set"] == feature_set].sort_values(
            "Metadata_Time"
        )
        reached = curve[curve["balanced_accuracy"] >= 0.8]
        assert not reached.empty, (
            f"{label} never reaches 0.8 in the curve, but the README "
            "quotes a timepoint where it does"
        )
        milestones[label] = int(reached["Metadata_Time"].iloc[0])

    rows = (
        (r"\| HCI first reaches 0\.8 accuracy \| (\d+) \|", "HCI", "HCI"),
        (r"\| SYTOX first reaches 0\.8 \| (\d+) \|", "SYTOX", "SYTOX"),
    )
    for pattern, label, name in rows:
        found = re.search(pattern, readme)
        assert found, f"the timing table has no milestone row for {name}"
        assert int(found.group(1)) == milestones[label], (
            f"the table says {name} first reaches 0.8 at timepoint "
            f"{found.group(1)}, but the curve gives {milestones[label]}"
        )

    lead = re.search(
        r"\| \*\*HCI's lead over SYTOX\*\* \| \*\*(\d+)\*\* \|", readme
    )
    assert lead, "the timing table has no row for HCI's lead"
    expected = milestones["SYTOX"] - milestones["HCI"]
    assert int(lead.group(1)) == expected, (
        f"the table gives HCI a lead of {lead.group(1)} timepoints, but "
        f"the two milestones differ by {expected}"
    )


def test_the_main_readme_copies_of_two_module_tables_match_their_files():
    """The third time a table was quoted twice and only one copy checked.

    Module 1's drift table and module 4's specification sweep are both
    repeated in the top-level README, and both copies were covered by
    nothing: the module copies had tests, which made the duplicates look
    tested. The plate-position row was the first instance of this and the
    sweep's difference column the second.

    The drift rows also carry their sign as a word, 'rose' or 'fell', so
    the word is checked against the sign rather than only the magnitude.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_json_results, read_results

    readme = (repo_root() / "README.md").read_text()

    drift_path = (
        repo_root()
        / "1.assess_photobleaching_and_clean"
        / "results"
        / "photobleaching_summary.json"
    )
    if drift_path.is_file():
        channels = {
            entry["channel"]: entry
            for entry in read_json_results(drift_path)["photobleaching"]
        }
        for label, key in (
            ("CL488", "CL488"),
            ("CL640", "CL640"),
            ("NucleoLive", "NucleoLive"),
            ("SYTOX Green", "SYTOXGreen"),
        ):
            row = re.search(
                rf"^\| {re.escape(label)} \| (rose|fell) ([\d.]+) SD \| "
                rf"tp (\d+) \| ([\d.]+) \|",
                readme,
                re.MULTILINE,
            )
            assert row, (
                f"the main README's drift table has no row for {label}"
            )
            entry = channels[key]
            direction = "rose" if entry["change_in_sd"] > 0 else "fell"
            assert row.group(1) == direction, (
                f"the main README says {label} {row.group(1)}, but its "
                f"change of {entry['change_in_sd']:+.3f} SD means it "
                f"{direction}"
            )
            for name, stated, actual in (
                ("drift", float(row.group(2)), abs(entry["change_in_sd"])),
                (
                    "onset timepoint",
                    float(row.group(3)),
                    float(entry["drift_onset_timepoint"]),
                ),
                ("R squared", float(row.group(4)), entry["r_squared"]),
            ):
                assert abs(stated - actual) < 0.006, (
                    f"the main README gives {label} a {name} of {stated} "
                    f"but the file gives {actual:.4f}"
                )

    sweep_path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "specification_sweep.parquet"
    )
    if sweep_path.is_file():
        sweep = read_results(sweep_path)
        for label, class_set in (
            ("all three", "all three"),
            ("pyroptosis / apoptosis", "pyro vs apop"),
            ("pyroptosis / control", "pyro vs control"),
            ("apoptosis / control", "apop vs control"),
        ):
            rows = sweep[sweep["class_set"] == class_set]
            hci = rows[rows["feature_set"] == "hci"].iloc[0]
            sytox = rows[rows["feature_set"] == "single_marker"].iloc[0]
            row = re.search(
                rf"^\| \*{{0,2}}{re.escape(label)}\*{{0,2}} \| "
                rf"\*{{0,2}}([+-][\d.]+)\*{{0,2}} \| "
                rf"\*{{0,2}}([+-][\d.]+)\*{{0,2}} \| "
                rf"\*{{0,2}}([+-][\d.]+)\*{{0,2}} \| "
                rf"\*{{0,2}}(<?[\d.]+)\*{{0,2}} \|",
                readme,
                re.MULTILINE,
            )
            assert row, (
                f"the main README's sweep table has no row for '{label}'"
            )
            stated_p = row.group(4)
            actual_p = float(sytox["p_value"])
            if stated_p.startswith("<"):
                assert actual_p < float(stated_p[1:]), (
                    f"'{label}' is given as p {stated_p} but the file "
                    f"gives {actual_p:.6f}"
                )
            else:
                assert abs(float(stated_p) - actual_p) < 0.002, (
                    f"'{label}' is given as p {stated_p} but the file "
                    f"gives {actual_p:.6f}"
                )
            for name, stated, actual in (
                ("HCI gain", float(row.group(1)),
                 float(hci["gain_above_floor"])),
                ("SYTOX gain", float(row.group(2)),
                 float(sytox["gain_above_floor"])),
                ("difference", float(row.group(3)),
                 float(sytox["hci_minus_sytox"])),
            ):
                assert abs(stated - actual) < 0.002, (
                    f"'{label}' is given a {name} of {stated} but the "
                    f"file gives {actual:.4f}"
                )


def _argparse_default(path, flag):
    """The default of one argparse flag, read from the script's own source.

    Reading the source rather than importing it matters here: these
    modules do their analysis at import time, so importing one to inspect
    its parser would run a model fit and overwrite a results file. That
    exact mistake is recorded in measure_floor_noise.py's own comments.
    """
    import ast

    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        attribute = getattr(node.func, "attr", None)
        if attribute != "add_argument":
            continue
        names = [
            a.value
            for a in node.args
            if isinstance(a, ast.Constant) and isinstance(a.value, str)
        ]
        if flag not in names:
            continue
        for keyword in node.keywords:
            if keyword.arg == "default" and isinstance(
                keyword.value, ast.Constant
            ):
                return keyword.value.value
    return None


def test_the_reachable_p_table_matches_the_scripts():
    """The p-value floor table, against the code rather than itself.

    Three rows, all uncovered. The arithmetic half is easy, 1/(n+1) for a
    permutation test and 1/2**n for a signed-rank test over n pairs. The
    half worth having is the resample COUNT: if a script's default moved
    from 20 to 50, every floor in this table would be wrong while its
    arithmetic stayed self-consistent.

    So the counts come from each script's argparse defaults, parsed from
    source. The modules run their analysis on import, so importing one to
    read its parser would fit a model and overwrite a results file.
    """
    import re

    from utils.config import repo_root

    readme = (repo_root() / "README.md").read_text()
    scripts = repo_root() / "4.predicting_cell_death_mode" / "scripts"

    for filename, flag in (
        ("test_plate_position.py", "--block-shuffles"),
        ("train_death_mode.py", "--null-repeats"),
    ):
        path = scripts / filename
        if not path.is_file():
            continue
        default = _argparse_default(path, flag)
        assert isinstance(default, int), (
            f"could not read {flag}'s default out of {filename}"
        )
        row = re.search(
            rf"^\| `{re.escape(filename)}`[^|]*\| (\d+) \| ([\d.]+) \|",
            readme,
            re.MULTILINE,
        )
        assert row, (
            f"the reachable-p table has no row for {filename}"
        )
        assert int(row.group(1)) == default, (
            f"the table says {filename} uses {row.group(1)} resamples, "
            f"but {flag} defaults to {default}"
        )
        floor = 1.0 / (default + 1)
        assert abs(float(row.group(2)) - floor) < 0.0006, (
            f"the table gives {filename} a smallest reachable p of "
            f"{row.group(2)}, but 1/({default}+1) is {floor:.4f}"
        )

    wilcoxon = re.search(
        r"^\| the per-timepoint Wilcoxon tests \| (\d+) pairs \| ([\d.]+) \|",
        readme,
        re.MULTILINE,
    )
    assert wilcoxon, "the reachable-p table has no Wilcoxon row"
    pairs = int(wilcoxon.group(1))
    floor = 1.0 / (2**pairs)
    assert abs(float(wilcoxon.group(2)) - floor) < 0.000005, (
        f"the table gives the Wilcoxon tests a smallest reachable p of "
        f"{wilcoxon.group(2)}, but with {pairs} pairs 1/2**{pairs} is "
        f"{floor:.6f}"
    )


def test_the_feature_direction_table_matches_its_file():
    """Eight measures split across a rises column and a falls column.

    The values were uncovered, but the column a measure sits in is the
    part worth constraining: the table's whole claim is that the low end
    and middle of each cell's intensity distribution rise while its spread
    and peak fall. Put MassDisplacement under 'Rises' and the prose stops
    following from the table, which no value check would notice.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "intensity_direction.parquet"
    )
    if not path.is_file():
        pytest.skip("the direction measurement has not been run")
    frame = read_results(path).set_index("measure")
    readme = (repo_root() / "README.md").read_text()

    start = readme.find("| Rises | | Falls | |")
    assert start != -1, (
        "the main README no longer carries the feature direction table"
    )
    section = readme[start : start + 500]

    rows = re.findall(
        r"^\| (\w*)\s*\| *([+-][\d.]+)? *\| (\w*)\s*\| *([+-][\d.]+)? *\|",
        section,
        re.MULTILINE,
    )
    checked = 0
    for rising, rising_value, falling, falling_value in rows:
        for measure, value, expected_sign, column in (
            (rising, rising_value, 1, "Rises"),
            (falling, falling_value, -1, "Falls"),
        ):
            if not measure or not value:
                continue
            assert measure in frame.index, (
                f"the direction table names '{measure}', which is not a "
                "measure in intensity_direction.parquet"
            )
            actual = float(frame.loc[measure, "mean_difference_sd"])
            assert actual * expected_sign > 0, (
                f"'{measure}' is listed under {column} but its mean "
                f"difference is {actual:+.3f}"
            )
            assert abs(float(value) - actual) < 0.006, (
                f"the direction table gives '{measure}' a difference of "
                f"{value} but the file gives {actual:+.4f}"
            )
            checked += 1
    assert checked >= 8, (
        f"only {checked} of the direction table's measures were read; "
        "the row format may have changed"
    )


def test_every_write_results_call_passes_a_window():
    """write_results takes the window positionally, and nothing checked it.

    I added a call to it that omitted the window, committed it, and the
    suite stayed green: no test runs these scripts, and a wrong arity is
    not an undefined name, so ruff's F821 does not see it either. The
    measurement then ran for forty minutes, printed its table, and died on
    the write.

    A results file that cannot remember its window is the one thing the
    whole audit depends on, so the call sites are checked directly.
    """
    import ast

    from utils.config import repo_root

    offenders = []
    for path in sorted(repo_root().glob("*/scripts/*.py")):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            name = getattr(node.func, "id", None) or getattr(
                node.func, "attr", None
            )
            if name != "write_results":
                continue
            keywords = {k.arg for k in node.keywords}
            if len(node.args) >= 3 or "window" in keywords:
                continue
            offenders.append(
                f"  {path.parent.parent.name}/{path.name}:{node.lineno} "
                f"passes {len(node.args)} positional arguments"
            )
    assert not offenders, (
        "these write_results calls do not pass a window, so the results "
        "file cannot record what it was computed under:\n"
        + "\n".join(offenders)
    )


def test_the_floor_noise_table_matches_its_file():
    """The measurement that settles whether a thin floor is biased.

    The audit used to tell readers that too few block shuffles
    UNDERESTIMATES the floor and so inflates every gain. That came from a
    single comparison, and regenerating another table moved the floor the
    other way. This table is the measurement that replaced the claim:
    twelve independent floor estimates at each shuffle count.

    Its point is the contrast between two columns. The mean barely moves,
    so a thin estimate is not systematically low; the spread halves from
    0.055 to 0.023, so it is noisy. Both halves are checked, and the bias
    column is checked as a difference from the 30-shuffle reference rather
    than as a number of its own.
    """
    import re

    from utils.config import repo_root
    from utils.results import read_results

    path = (
        repo_root()
        / "4.predicting_cell_death_mode"
        / "results"
        / "floor_noise.parquet"
    )
    if not path.is_file():
        pytest.skip("the floor-noise measurement has not been run")
    frame = read_results(path)
    reference = frame.loc[frame["n_shuffles"] == 30, "floor"].mean()
    readme = (repo_root() / "README.md").read_text()

    start = readme.find(
        "| Shuffles | Mean floor | Spread (sd) | Bias against 30 |"
    )
    assert start != -1, (
        "the main README no longer carries the floor-noise table"
    )
    section = readme[start : start + 400]

    rows = re.findall(
        r"^\| (\d+) \| \*{0,2}([\d.]+)\*{0,2} \| \*{0,2}([\d.]+)\*{0,2} \| "
        r"\*{0,2}([+-]?[\d.]+)\*{0,2} \|",
        section,
        re.MULTILINE,
    )
    assert len(rows) == 5, (
        f"the floor-noise table has {len(rows)} readable rows, expected 5"
    )
    for shuffles, mean, spread, bias in rows:
        estimates = frame.loc[
            frame["n_shuffles"] == int(shuffles), "floor"
        ]
        assert not estimates.empty, (
            f"floor_noise.parquet holds no estimates at {shuffles} shuffles"
        )
        for name, stated, actual in (
            ("mean floor", float(mean), float(estimates.mean())),
            ("spread", float(spread), float(estimates.std())),
            (
                "bias against 30",
                float(bias),
                float(estimates.mean() - reference),
            ),
        ):
            assert abs(stated - actual) < 0.0006, (
                f"at {shuffles} shuffles the table gives a {name} of "
                f"{stated} but the file gives {actual:+.4f}"
            )

    spreads = [
        float(frame.loc[frame["n_shuffles"] == n, "floor"].std())
        for n in (3, 30)
    ]
    assert spreads[0] > spreads[1], (
        "the table's whole point is that the spread shrinks with more "
        f"shuffles, but the file has {spreads[0]:.3f} at 3 and "
        f"{spreads[1]:.3f} at 30"
    )


def test_the_superseded_tables_keep_their_historical_numbers():
    """Two tables that must NOT be reconciled with the current files.

    Both record what an earlier run produced, kept because the README
    draws a lesson from having read them wrongly: the first was taken as a
    systematic bias and repeated in ten places, the second as SYTOX gaining
    more than HCI from correct labels. The surrounding prose is about the
    correction, so these numbers are quoted history and differ from what
    the pipeline computes today ON PURPOSE.

    I nearly pinned them to the live measurement, which would have been the
    opposite of right. They are pinned as literals instead, so a sweep
    reports them covered and nobody, me included, quietly 'fixes' them into
    agreement with numbers they were never meant to match.
    """
    from utils.config import repo_root

    readme = (repo_root() / "README.md").read_text()

    historical = (
        (
            "the three-shuffle floor I misread as a bias",
            ["| 3 | 0.478 | +0.262 |", "| 15 | 0.524 | **+0.217** |"],
        ),
        (
            "the shuffle-and-step table behind the retracted SYTOX claim",
            [
                "| few, 24 | +0.123 | **+0.185** | 0.062 |",
                "| 15, 24 | +0.137 | +0.162 | 0.025 |",
                "| **20, 8** | **+0.109** | **+0.111** | **0.002** |",
            ],
        ),
    )
    for description, rows in historical:
        for row in rows:
            assert row in readme, (
                f"a row of {description} has changed: {row!r} is no longer "
                "in the main README. These are superseded numbers kept to "
                "show a correction, not live results, so they should not "
                "be updated to match the current files"
            )


def _expand_well_range(spec):
    """Expand 'C2-H2' into C2..H2, leaving bare wells alone.

    The plate's wells are a row letter and a column number, so a range
    walks the letter and holds the number.
    """
    wells = []
    for part in spec.replace("\u2013", "-").split(","):
        part = part.strip()
        if not part or part == "\u2014":
            continue
        if "-" in part:
            first, last = part.split("-")
            first, last = first.strip(), last.strip()
            assert first[1:] == last[1:], (
                f"well range {part!r} crosses columns, which this "
                "expansion does not handle"
            )
            for letter in range(ord(first[0]), ord(last[0]) + 1):
                wells.append(chr(letter) + first[1:])
        else:
            wells.append(part)
    return wells


def test_the_plate_design_table_agrees_with_the_split():
    """The design table and well_split.json describe the same plate.

    Neither file knows about the other: the table is prose listing wells
    per treatment, the split is the machine-readable train/test/held_out
    division. They have to describe the same 40 wells, and which
    treatments are labelled has to match which wells are held out. A
    mistyped well in either one shows up here without loading a byte of
    profile data.

    The four treatments whose death mode is unconfirmed are exactly the
    24 held-out wells; the three labelled ones are exactly train plus test.
    """
    import json
    import re

    from utils.config import repo_root

    readme = (repo_root() / "README.md").read_text()
    split = json.loads(
        (repo_root() / "config" / "well_split.json").read_text()
    )

    start = readme.find(
        "| Treatment | Doses | Wells | Expected death mode |"
    )
    assert start != -1, (
        "the main README no longer carries the plate design table"
    )
    section = readme[start : start + 900]
    rows = re.findall(
        r"^\| ([^|]+?) \| ([^|]*?) \| ([^|]+?) \| ([^|]+?) \|$",
        section,
        re.MULTILINE,
    )
    rows = [r for r in rows if r[0] not in ("Treatment", "---")]
    assert len(rows) == 7, (
        f"the design table has {len(rows)} treatment rows, expected 7"
    )

    labelled, unconfirmed, every = set(), set(), []
    for treatment, _doses, wells, expected in rows:
        found = _expand_well_range(wells)
        every.extend(found)
        if expected.strip().endswith("?"):
            unconfirmed.update(found)
        else:
            labelled.update(found)

    assert len(every) == len(set(every)), (
        "the design table lists a well under more than one treatment: "
        f"{sorted({w for w in every if every.count(w) > 1})}"
    )
    assert len(every) == 40, (
        f"the design table accounts for {len(every)} wells, but the plate "
        "has 40"
    )

    held_out = set(split["held_out"])
    assert unconfirmed == held_out, (
        "the treatments the table marks unconfirmed do not match the "
        "split's held-out wells.\n"
        f"  only in the table: {sorted(unconfirmed - held_out)}\n"
        f"  only in the split: {sorted(held_out - unconfirmed)}"
    )
    trained_on = set(split["train"]) | set(split["test"])
    assert labelled == trained_on, (
        "the treatments the table gives a definite death mode do not match "
        "the split's train and test wells.\n"
        f"  only in the table: {sorted(labelled - trained_on)}\n"
        f"  only in the split: {sorted(trained_on - labelled)}"
    )


def test_the_stated_split_shape_matches_the_split_file():
    """'stratified 3/4/4 train and 1/2/2 test', against the file.

    A number in prose rather than in a table, which matters because the
    cell sweep only perturbs table rows: every figure written into a
    sentence is unchecked unless something like this pins it. This one
    describes the split the whole repository trains on.

    Control first in both triples, matching the class order of the table
    the sentence follows.
    """
    import json
    import re

    from utils.config import repo_root

    readme = (repo_root() / "README.md").read_text()
    split = json.loads(
        (repo_root() / "config" / "well_split.json").read_text()
    )
    stated = re.search(
        r"stratified (\d+)/(\d+)/(\d+)\s+train and (\d+)/(\d+)/(\d+) test",
        readme,
    )
    assert stated, (
        "the main README no longer states the split's shape as "
        "'stratified a/b/c train and d/e/f test'"
    )

    counts = {}
    for name in ("train", "test"):
        wells = set(split[name])
        control = {w for w in wells if w in {"B2", "F4", "M3", "M4"}}
        apoptosis = {w for w in wells if w[1:] == "2"} - control
        pyroptosis = {w for w in wells if w[1:] == "3"} - control
        counts[name] = (len(control), len(apoptosis), len(pyroptosis))
        assert len(control) + len(apoptosis) + len(pyroptosis) == len(
            wells
        ), (
            f"the {name} wells include one this test cannot classify: "
            f"{sorted(wells - control - apoptosis - pyroptosis)}"
        )

    for name, offset in (("train", 1), ("test", 4)):
        said = tuple(int(stated.group(offset + i)) for i in range(3))
        assert said == counts[name], (
            f"the README says the {name} wells are {'/'.join(map(str, said))} "
            f"control/apoptosis/pyroptosis, but well_split.json gives "
            f"{'/'.join(map(str, counts[name]))}"
        )

    assert counts["test"][0] == 1, (
        "the README's paragraph about a single control test well is no "
        f"longer true: the split has {counts['test'][0]}"
    )


def test_the_quiet_against_active_separation_is_reproducible():
    """A statistic no script computed, recovered and pinned.

    The main README's sharpest caveat about module 2 rests on one
    parenthesis: the averages do separate, 0.330 against 0.633 at
    p = 0.0093, but the ranking fails where the hypothesis lives. No script
    produces those three numbers and no results file holds them, so they
    were unverifiable and unpinnable at once, like the floor-noise table
    before its script learned to write.

    They turn out to be exactly reproducible. The quiet group is the five
    treatments module 2's table marks 'yes' and the active group is the
    other eight, which recovers 0.3298, 0.6332 and 0.0093 to every digit
    quoted. So the split is taken from that column rather than written
    down here: changing a yes to a no moves both means, and the test says
    so instead of silently agreeing.
    """
    import re

    import pandas as pd
    from scipy.stats import mannwhitneyu

    from utils.config import repo_root

    root = repo_root()
    path = root / "2.EDA" / "results" / "map_over_time.parquet"
    if not path.is_file():
        pytest.skip("the mAP results file has not been generated yet")
    frame = pd.read_parquet(path)
    per_treatment = (
        frame[frame["feature_set"] == "hci"]
        .groupby("Metadata_treatment")["mean_average_precision"]
        .mean()
    )

    table = (root / "2.EDA" / "README.md").read_text()
    section = table[table.find("| Treatment | mAP | quiet? |") :][:700]
    marked = re.findall(
        r"^\| \*{0,2}([A-Za-z][^|*]*?)\*{0,2} \| \*{0,2}[\d.]+\*{0,2} \| "
        r"(yes|no) \|",
        section,
        re.MULTILINE,
    )
    assert marked, "module 2's mAP table has no quiet? column to read"

    def normalise(name):
        return re.sub(r"[^a-z0-9]", "", name.lower())

    available = {normalise(t): t for t in per_treatment.index}
    quiet = []
    for name, verdict in marked:
        if verdict != "yes":
            continue
        matches = [v for k, v in available.items()
                   if k.startswith(normalise(name))]
        assert len(matches) == 1, (
            f"'{name.strip()}' matches {len(matches)} treatments"
        )
        quiet.append(matches[0])
    assert len(quiet) == 5, (
        f"module 2's table marks {len(quiet)} treatments quiet; the "
        "separation statistic in the main README was computed over 5"
    )
    active = [t for t in per_treatment.index if t not in quiet]

    readme = (root / "README.md").read_text()
    stated = re.search(
        r"\(([\d.]+) against ([\d.]+), p = ([\d.]+)\)", readme
    )
    assert stated, (
        "the main README no longer states the quiet-against-active "
        "separation as '(x against y, p = z)'"
    )
    for name, said, actual in (
        ("quiet mean", float(stated.group(1)),
         float(per_treatment[quiet].mean())),
        ("active mean", float(stated.group(2)),
         float(per_treatment[active].mean())),
        (
            "p value",
            float(stated.group(3)),
            float(
                mannwhitneyu(
                    per_treatment[active],
                    per_treatment[quiet],
                    alternative="greater",
                ).pvalue
            ),
        ),
    ):
        assert abs(said - actual) < 0.0006, (
            f"the README gives a {name} of {said} for the "
            f"quiet-against-active separation, but the file gives "
            f"{actual:.4f}"
        )


def test_the_prose_restatements_match_their_sources():
    """Numbers repeated in sentences beside the tables that pin them.

    The prose sweep found 181 of 182 prose numbers unchecked, and the
    largest group was this: a figure whose table is watertight, restated in
    a sentence that nothing watches. It is the quoted-twice problem in a
    second format, so the sentence is checked against the same source its
    table uses, not against the table.

    Every pattern here uses \\s+ between words. These sentences wrap, and a
    literal space in a regex that spans a line break silently never
    matches: an assertion of mine died that way earlier, and passed for as
    long as it was dead.
    """
    import re

    from utils.config import load_config, repo_root
    from utils.results import read_results

    config = load_config()
    root = repo_root()
    readme = (root / "README.md").read_text()
    module4 = (root / "4.predicting_cell_death_mode" / "README.md").read_text()

    curve_path = (
        root
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_over_time.parquet"
    )
    if curve_path.is_file() and config.minutes_per_timepoint is not None:
        curve = read_results(curve_path)
        milestones = {}
        for feature_set in ("hci", "single_marker"):
            rows = curve[curve["feature_set"] == feature_set].sort_values(
                "Metadata_Time"
            )
            reached = rows[rows["balanced_accuracy"] >= 0.8]
            assert not reached.empty, f"{feature_set} never reaches 0.8"
            milestones[feature_set] = int(reached["Metadata_Time"].iloc[0])

        headline = re.search(
            r"HCI\s+reaches\s+a\s+balanced\s+accuracy\s+of\s+([\d.]+)\s+at\s+"
            r"([\d.]+)\s+hours\s+and\s+SYTOX\s+at\s+([\d.]+)\s+hours,\s+a\s+"
            r"lead\s+of\s+([\d.]+)\s+hours",
            module4,
        )
        assert headline, (
            "module 4's README no longer opens with the hours-to-0.8 "
            "sentence, or its wording changed"
        )
        assert abs(float(headline.group(1)) - 0.8) < 1e-9, (
            f"the sentence quotes a threshold of {headline.group(1)}, but "
            "the module reports when each set reaches 0.8"
        )
        for name, stated, timepoints in (
            ("HCI", float(headline.group(2)), milestones["hci"]),
            ("SYTOX", float(headline.group(3)), milestones["single_marker"]),
            (
                "the lead",
                float(headline.group(4)),
                milestones["single_marker"] - milestones["hci"],
            ),
        ):
            expected = config.hours(timepoints)
            assert abs(stated - expected) < 0.051, (
                f"module 4's opening sentence gives {name} as {stated} "
                f"hours, but {timepoints} timepoints is {expected:.1f} h"
            )

    position_path = (
        root
        / "4.predicting_cell_death_mode"
        / "results"
        / "plate_position.parquet"
    )
    if position_path.is_file():
        position = read_results(position_path)
        # The column is 'check', not 'feature_set': this file records named
        # checks (position_only, block_shuffle_hci, ...) rather than feature
        # sets, which the other module 4 files do use.
        hci = position[position["check"] == "block_shuffle_hci"].iloc[0]
        quoted = re.search(
            r"real\s+labels\s+add\s+\*\*\+([\d.]+)\*\*\s+on\s+top\s+of\s+"
            r"that\.\s+Quote\s+the\s+\+([\d.]+),\s+not\s+the\s+([\d.]+),",
            readme,
        )
        assert quoted, (
            "the main README no longer carries the 'quote the gain, not "
            "the accuracy' sentence, or its wording changed"
        )
        assert quoted.group(1) == quoted.group(2), (
            f"the sentence states a gain of +{quoted.group(1)} and then "
            f"tells the reader to quote +{quoted.group(2)}"
        )
        for name, stated, actual in (
            ("gain", float(quoted.group(1)),
             float(hci["gain_above_floor"])),
            ("accuracy", float(quoted.group(3)), float(hci["accuracy"])),
        ):
            assert abs(stated - actual) < 0.002, (
                f"the sentence gives a plate-position {name} of {stated} "
                f"but the file gives {actual:.4f}"
            )

    noise_path = (
        root / "4.predicting_cell_death_mode" / "results" / "floor_noise.parquet"
    )
    if noise_path.is_file():
        noise = read_results(noise_path)
        spread = float(noise.loc[noise["n_shuffles"] == 3, "floor"].std())
        sentence = re.search(
            r"At\s+3\s+block\s+shuffles\s+the\s+floor\s+estimate\s+has\s+a\s+"
            r"standard\s+deviation\s+of\s+([\d.]+)",
            readme,
        )
        assert sentence, (
            "the main README no longer states the three-shuffle floor's "
            "standard deviation, or its wording changed"
        )
        assert abs(float(sentence.group(1)) - spread) < 0.0006, (
            f"the sentence gives the three-shuffle spread as "
            f"{sentence.group(1)} but the file gives {spread:.4f}"
        )


def test_the_hci_earlier_adjudication_matches_its_files():
    """The table that decides whether 'HCI detects earlier' survives.

    Three rows across two modules, all uncovered, and they are the basis
    for the README's conclusion that detecting earlier is unresolved while
    being more specific is supported. Module 2 says yes on mAP; module 3
    says no on per-well onset under both metrics, which is why the claim
    is not made.

    The verdict word is checked against its own p-value, because the word
    is the finding. A row reading 'yes' beside p = 0.22 would be the
    conclusion this repository exists to avoid, and no numeric check would
    catch it.
    """
    import re

    from scipy.stats import wilcoxon

    from utils.config import repo_root
    from utils.results import read_results

    root = repo_root()
    readme = (root / "README.md").read_text()
    start = readme.find("| Measure | HCI earlier? |")
    assert start != -1, (
        "the main README no longer carries the HCI-earlier adjudication"
    )
    section = readme[start : start + 420]

    advantage_path = root / "2.EDA" / "results" / "hci_advantage.parquet"
    if advantage_path.is_file():
        advantage = read_results(advantage_path).set_index("comparison")
        row = re.search(
            r"^\| Module 2, mAP curves \| (\w+), \+([\d.]+) early, "
            r"p = ([\d.]+) \|",
            section,
            re.MULTILINE,
        )
        assert row, "the adjudication has no module 2 row"
        # The row quotes the per-treatment comparison, 12 treatment means
        # rather than 156 well-timepoint pairs, which is the conservative
        # unit the rest of the README uses for this claim.
        per_treatment = advantage.loc["per-treatment means"]
        for name, stated, actual in (
            ("advantage", float(row.group(2)),
             float(per_treatment["mean_advantage"])),
            ("p value", float(row.group(3)),
             float(per_treatment["p_value"])),
        ):
            assert abs(stated - actual) < 0.0006, (
                f"the adjudication gives module 2 an {name} of {stated} "
                f"but hci_advantage.parquet gives {actual:.4f}"
            )
        verdict = row.group(1)
        expected = "yes" if float(per_treatment["p_value"]) < 0.05 else "no"
        assert verdict == expected, (
            f"the adjudication answers '{verdict}' for module 2 at "
            f"p = {per_treatment['p_value']:.4f}, which reads as "
            f"'{expected}'"
        )

    for filename, label in (
        ("onset_timing_euclidean.parquet", "Euclidean"),
        ("onset_timing.parquet", "cosine"),
    ):
        path = root / "3.compare_sytox_to_CL" / "results" / filename
        if not path.is_file():
            continue
        leads = read_results(path)["lead"].dropna()
        assert not leads.empty, f"{filename} holds no per-well leads"
        p_value = float(wilcoxon(leads, alternative="greater").pvalue)
        median = float(leads.median())

        row = re.search(
            rf"^\| Module 3, per-well onset, {label} \| (\w+), median lead "
            rf"([\d.-]+), p = ([\d.]+) \|",
            section,
            re.MULTILINE,
        )
        assert row, f"the adjudication has no module 3 {label} row"
        assert abs(float(row.group(2)) - median) < 0.51, (
            f"the adjudication gives the {label} median lead as "
            f"{row.group(2)} but the file gives {median:.1f}"
        )
        assert abs(float(row.group(3)) - p_value) < 0.006, (
            f"the adjudication gives the {label} p-value as "
            f"{row.group(3)} but the file gives {p_value:.4f}"
        )
        verdict = row.group(1)
        expected = "yes" if p_value < 0.05 else "no"
        assert verdict == expected, (
            f"the adjudication answers '{verdict}' for module 3 {label} at "
            f"p = {p_value:.4f}, which reads as '{expected}'"
        )


def _display_tolerance(literal):
    """Half a display unit at the precision the literal is written in.

    Neither a fixed absolute nor a relative tolerance works across this
    repository's numbers. An absolute 0.006 cannot see 3.6e-05 move to
    3.6e-04, a whole order of magnitude, and a 5% relative tolerance
    rejects 0.006 as a rendering of 0.005696, which is simply correct to
    three decimals. Both of those were live in this file at different
    points today.

    What a written number actually claims is its own precision: 0.006 says
    the value lies within 0.0005 of it, and 3.6e-05 says within 0.05e-05.
    So the tolerance comes from the string rather than from a constant.
    """
    text = literal.strip().lstrip("+")
    mantissa, _, exponent = text.lower().partition("e")
    decimals = len(mantissa.partition(".")[2])
    unit = 0.5 * 10**-decimals
    if exponent:
        unit *= 10 ** int(exponent)
    return unit + 1e-15


def test_the_two_window_tables_match_their_files():
    """Early against late, in both modules, including the odd late row.

    Module 2's table reports the mAP advantage per window with two
    p-values, per pair and per treatment, and module 4's reports the
    balanced-accuracy advantage with the share of timepoints HCI wins.

    Module 4's late row is the one to keep honest: HCI wins only 39% of
    late timepoints yet the one-sided test reads p = 0.037, because the
    few timepoints it wins it wins by more. A share and a p-value that
    point opposite ways look like a typo to anyone tidying, so both are
    pinned to the same file rather than to each other.
    """
    import re

    from scipy.stats import wilcoxon

    from utils.config import repo_root
    from utils.results import read_results

    root = repo_root()
    readme = (root / "README.md").read_text()

    advantage_path = root / "2.EDA" / "results" / "hci_advantage.parquet"
    if advantage_path.is_file():
        advantage = read_results(advantage_path).set_index("comparison")
        start = readme.find(
            "| Window | Mean advantage | p per pair | p per treatment (n=12) |"
        )
        assert start != -1, (
            "the main README no longer carries module 2's window table"
        )
        section = readme[start : start + 300]
        for label, key, has_treatment in (
            ("early, tp < 100", "early (<100)", True),
            ("late, tp >= 100", "late (>=100)", False),
        ):
            row = re.search(
                rf"^\| {re.escape(label)} \| \+([\d.]+) \| ([\d.e-]+) \| "
                rf"([\d.-]+) \|",
                section,
                re.MULTILINE,
            )
            assert row, f"module 2's window table has no '{label}' row"
            entry = advantage.loc[key]
            # An absolute tolerance is useless on 3.6e-05: moving it to
            # 3.6e-04, an order of magnitude, stays well inside 0.006 and
            # the first version of this test passed it. Small values are
            # compared relatively, so the digits have to match whatever the
            # exponent is.
            for name, literal, actual in (
                ("advantage", row.group(1),
                 float(entry["mean_advantage"])),
                ("p per pair", row.group(2),
                 float(entry["p_value"])),
            ):
                stated = float(literal)
                assert abs(stated - actual) <= _display_tolerance(
                    literal
                ), (
                    f"module 2's window table gives '{label}' an {name} of "
                    f"{stated} but the file gives {actual:.6g}"
                )
            if has_treatment:
                per_treatment = advantage.loc["per-treatment means"]
                assert abs(
                    float(row.group(3)) - float(per_treatment["p_value"])
                ) < 0.0006, (
                    f"module 2's window table gives '{label}' a "
                    f"per-treatment p of {row.group(3)} but the file gives "
                    f"{per_treatment['p_value']:.4f}"
                )
            else:
                assert row.group(3) == "-", (
                    "the late row quotes a per-treatment p of "
                    f"{row.group(3)}, but the late window has no "
                    "per-treatment comparison in the file"
                )

    curve_path = (
        root
        / "4.predicting_cell_death_mode"
        / "results"
        / "death_mode_over_time.parquet"
    )
    if curve_path.is_file():
        curve = read_results(curve_path)
        wide = curve.pivot_table(
            index="Metadata_Time",
            columns="feature_set",
            values="balanced_accuracy",
        ).dropna(subset=["hci", "single_marker"])
        start = readme.find("| Window | Mean advantage | HCI wins | p |")
        assert start != -1, (
            "the main README no longer carries module 4's window table"
        )
        section = readme[start : start + 300]
        for label, subset in (
            ("early, tp < 100", wide[wide.index < 100]),
            ("late, tp >= 100", wide[wide.index >= 100]),
        ):
            difference = subset["hci"] - subset["single_marker"]
            assert not difference.empty, f"no {label} timepoints in the curve"
            row = re.search(
                rf"^\| {re.escape(label)} \| \+([\d.]+) \| (\d+)% \| "
                rf"([\d.]+) \|",
                section,
                re.MULTILINE,
            )
            assert row, f"module 4's window table has no '{label}' row"
            for name, stated, actual, tolerance in (
                ("advantage", float(row.group(1)),
                 float(difference.mean()), 0.0006),
                ("win share", float(row.group(2)) / 100,
                 float((difference > 0).mean()), 0.01),
                (
                    "p value",
                    float(row.group(3)),
                    float(wilcoxon(difference, alternative="greater").pvalue),
                    0.0006,
                ),
            ):
                assert abs(stated - actual) < tolerance, (
                    f"module 4's window table gives '{label}' a {name} of "
                    f"{stated} but the file gives {actual:.5f}"
                )


def test_the_notebook_argv_helper_answers_for_both_places():
    """A script reads the command line, a notebook takes the defaults.

    The converted scripts/ copies are what run_all.sh executes with real
    flags, and the notebooks are what a person opens. The same code serves
    both, so this helper is the only thing standing between a notebook and
    argparse choking on the kernel's own -f /run/user/.../kernel.json.
    """
    import builtins

    from utils.notebooks import in_notebook, notebook_argv, run_step

    assert in_notebook() is False, (
        "pytest is not a notebook, so in_notebook must say so"
    )
    assert notebook_argv() is None, (
        "as a script the helper must return None, so argparse reads the "
        "real command line that run_all.sh passes"
    )

    # Stand in for IPython the way IPython does it, by putting get_ipython
    # into builtins. Importing IPython would not answer the question: it
    # imports fine in a plain script too, now that ipykernel is installed.
    builtins.get_ipython = lambda: object()  # type: ignore[attr-defined]
    try:
        assert in_notebook() is True, (
            "with get_ipython in builtins the helper must report a notebook"
        )
        assert notebook_argv() == [], (
            "inside a notebook the helper must return an empty list, so "
            "argparse takes every default instead of parsing kernel flags"
        )
    finally:
        del builtins.get_ipython  # type: ignore[attr-defined]

    assert notebook_argv() is None, "the builtins change must not leak"

    # run_step raises only on a non-zero status: a notebook showing a
    # SystemExit traceback after a successful run reads as a crash, and a
    # script that swallows a failure lets run_all.sh walk past it.
    assert run_step(lambda argv: 0, argv=[]) == 0
    assert run_step(lambda argv: None, argv=[]) == 0, (
        "a main that returns None has succeeded"
    )
    try:
        run_step(lambda argv: 3, argv=[])
    except SystemExit as exit_status:
        assert exit_status.code == 3, (
            "the failing status must reach the shell unchanged"
        )
    else:
        raise AssertionError("run_step must raise SystemExit on a failure")
