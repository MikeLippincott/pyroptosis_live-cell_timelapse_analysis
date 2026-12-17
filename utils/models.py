"""The classifier every death-mode result depends on.

This lived in `4.predicting_cell_death_mode/scripts/train_death_mode.py`,
and six other scripts imported it from there by putting that script's
directory on `sys.path`. That worked only because train_death_mode keeps
every statement under `if __name__ == "__main__"`: one line of
module-level work added to it would have run once per importer.

A definition this load-bearing does not belong in a script.
"""

from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def build_model(seed: int) -> object:
    """Return the classifier.

    Logistic regression is chosen over a stronger model on purpose: which
    features carry the death-mode signal is a scientific question, and a
    linear model names them. Regularization is strong because there are
    far more features than wells.

    Args:
        seed: Random seed.

    Returns:
        A scikit-learn pipeline that scales then classifies.
    """
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(
            # alpha is the regularization strength in scikit-learn 1.7 and
            # later, replacing the inverse C. 100 is strong, which is what
            # roughly 1,300 features over 16 labelled wells needs. Those
            # 16 are 11 train and 5 test; leave-one-well-out uses all of
            # them, fitting 15 at a time.
            alpha=100.0,
            l1_ratio=0.0,  # ridge: keep every feature, shrink them all
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        ),
    )
