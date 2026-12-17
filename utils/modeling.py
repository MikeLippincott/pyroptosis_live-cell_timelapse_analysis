"""Model and cross-validation pieces shared by the module 4 notebooks.

Kept here, and not repeated in each notebook, because every notebook must use *exactly* the same
preprocessing, estimator and fold assignment for the comparisons between feature sets to be matched.
"""

from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# How the regularization strength was fixed. ANALYSIS_PLAN.md section 8.2 proposes a grid (C in 0.01-10, l1_ratio 0.1-0.9). With
# 12-16 independent wells a nested search would leave 4-5 training wells per inner fold, so one configuration is fixed and the
# grid is run only as a sensitivity analysis, never to choose the reported model.
#
# The first configuration tried, C = 0.1, was degenerate: balanced accuracy was exactly 0.5 for every feature set at the three
# timepoints inspected (1, 30, 100), which is what a model with all coefficients shrunk to zero produces. The rule used instead
# looks only at training fits, never at a score: the smallest C in the plan's grid for which both the HCI and the SYTOX model
# keep at least 5 non-zero coefficients when fitted on the 12 primary wells at l1_ratio = 0.5. Measured over 12 timepoints spread
# across the run: C = 0.1 gives 12 (HCI) and 4 (SYTOX), C = 1 gives 49 and 28. Hence C = 1.
DEFAULT_C = 1.0
DEFAULT_L1_RATIO = 0.5
SEED = 42


def make_model(
    C: float = DEFAULT_C,
    l1_ratio: float = DEFAULT_L1_RATIO,
    seed: int = SEED,
    max_iter: int = 10000,
):
    """Median imputation -> standardization -> elastic-net logistic regression.

    scikit-learn >= 1.10 replaced ``penalty`` and ``C`` by ``alpha`` and ``l1_ratio``. The objective is
    ``mean log-loss + alpha * (l1_ratio * |w|_1 + 0.5 * (1 - l1_ratio) * |w|_2^2) / n``, so ``alpha = 1 / C`` reproduces the
    ``C`` of the plan exactly (checked: identical coefficients). The whole pipeline is refit on the training wells of each fold,
    so imputation and scaling never see held-out wells.
    """
    return make_pipeline(
        SimpleImputer(strategy="median"),
        StandardScaler(),
        LogisticRegression(
            l1_ratio=l1_ratio,
            alpha=1.0 / C,
            solver="saga",
            class_weight="balanced",
            max_iter=max_iter,
            random_state=seed,
        ),
    )


def assign_folds(labels: pd.Series, n_splits: int, seed: int) -> pd.Series:
    """Assign each *well* to a fold, stratified by class.

    ``labels`` is indexed by well. Every row of a well belongs to the same fold, because folds are assigned to wells and
    rows are looked up through them. The same assignment is reused across timepoints and feature sets.
    """
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    wells = labels.index.to_numpy()
    fold = np.full(len(wells), -1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        for k, (_, test) in enumerate(
            splitter.split(np.zeros(len(wells)), labels.to_numpy(), groups=wells)
        ):
            fold[test] = k
    assert (fold >= 0).all()
    return pd.Series(fold, index=labels.index, name="fold")


def oof_probabilities(
    X: np.ndarray,
    y: np.ndarray,
    fold: np.ndarray,
    classes: np.ndarray,
    model_kwargs: dict | None = None,
):
    """Out-of-fold class probabilities. Returns an (n, n_classes) array and the number of non-converged fits."""
    model_kwargs = model_kwargs or {}
    out = np.full((len(y), len(classes)), np.nan)
    not_converged = 0
    for k in np.unique(fold):
        tr, te = fold != k, fold == k
        model = make_model(**model_kwargs)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X[tr], y[tr])
        not_converged += any(issubclass(w.category, ConvergenceWarning) for w in caught)
        proba = model.predict_proba(X[te])
        cols = np.searchsorted(classes, model.classes_)
        out[np.ix_(np.flatnonzero(te), cols)] = proba
    out = np.nan_to_num(out, nan=0.0)
    return out, not_converged


def balanced_accuracy_from_labels(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean per-class recall. Classes absent from y_true are ignored."""
    recalls = [np.mean(y_pred[y_true == c] == c) for c in np.unique(y_true)]
    return float(np.mean(recalls))


# ---------------------------------------------------------------------------------------------------------------------
# Shared by the module 4 notebooks
# ---------------------------------------------------------------------------------------------------------------------
N_BASELINE = 3  # timepoints averaged to form each well's own baseline (first 30 nominal minutes)
N_SPLITS = 3
N_REPEATS = 10


def load_wells(root_dir):
    """Well-level feature-selected profiles with treatment labels, ordered by well and time."""
    w = pd.read_parquet(root_dir / "data/interim/well_level_feature_selected.parquet")
    return w.sort_values(["Metadata_Time", "Metadata_Well"]).reset_index(drop=True)


def delta_from_baseline(
    w: pd.DataFrame, cols: list[str], n_baseline: int = N_BASELINE
) -> pd.DataFrame:
    """Subtract each well's own mean over its first ``n_baseline`` timepoints.

    Removes anything constant within a well (position, seeding density, well-specific staining offsets) and keeps only the
    change over time. It cannot remove a *time course* that differs by position. Wells are never mixed, so no information
    crosses wells and this is safe to compute before cross-validation.
    """
    base = w.loc[w.Metadata_Time <= n_baseline].groupby("Metadata_Well")[cols].mean()
    out = w.copy()
    out[cols] = w[cols].to_numpy() - base.reindex(w["Metadata_Well"]).to_numpy()
    return out


def fold_matrix(
    labels: pd.Series, n_repeats: int = N_REPEATS, n_splits: int = N_SPLITS, seed0: int = SEED
) -> pd.DataFrame:
    """Fold assignment of every well for every repeat (rows = repeats). Identical for all feature sets and timepoints."""
    return pd.DataFrame(
        [assign_folds(labels, n_splits, seed0 + r) for r in range(n_repeats)]
    ).rename_axis("repeat")


def cv_well_scores(
    X: np.ndarray,
    y: np.ndarray,
    folds: np.ndarray,
    n_classes: int,
    model_kwargs: dict | None = None,
):
    """Repeated grouped CV at one timepoint. ``folds`` is (n_repeats, n_wells); one row of X is one well.

    Returns the fraction of repeats in which each well was classified correctly, its mean out-of-fold probability for every
    class, and the number of non-converged fits. Balanced accuracy is linear in the per-well correctness, so the mean over
    repeats of the balanced accuracy equals the balanced accuracy of the per-well fractions, which is what is stored.
    """
    classes = np.arange(n_classes)
    correct = np.zeros(len(y))
    proba = np.zeros((len(y), n_classes))
    bad = 0
    for f in folds:
        p, n = oof_probabilities(X, y, f, classes, model_kwargs)
        correct += p.argmax(1) == y
        proba += p
        bad += n
    return correct / len(folds), proba / len(folds), bad


def balanced_accuracy_from_correct(correct: np.ndarray, y: np.ndarray) -> float:
    return float(np.mean([correct[y == c].mean() for c in np.unique(y)]))
