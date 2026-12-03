"""The only trained part: standardise + multinomial logistic regression.

Scored with stratified k-fold CV. C='auto' chooses the regularisation inside each training fold.
"""

import warnings

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

C_GRID = (0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0)


def make_readout(C: float = 1.0, max_iter: int = 3000):
    """Standardiser + L2-regularised logistic regression (linear decision boundaries)."""
    return make_pipeline(
        StandardScaler(),
        LogisticRegression(C=C, max_iter=max_iter),
    )


def fit_readout(X, y, C="auto", seed: int = 0, n_jobs: int = 1):
    """Fit one readout on (X, y). C="auto" picks C by inner CV on these clips only.

    Returns (fitted model, chosen C).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        if C != "auto":
            clf = make_readout(C=float(C)).fit(X, y)
            return clf, float(C)
        n_min = int(np.min(np.bincount(np.unique(y, return_inverse=True)[1])))
        inner = StratifiedKFold(n_splits=max(2, min(3, n_min)), shuffle=True, random_state=seed)
        gs = GridSearchCV(make_readout(max_iter=2000), {"logisticregression__C": list(C_GRID)},
                          cv=inner, n_jobs=n_jobs)
        gs.fit(X, y)
        return gs.best_estimator_, float(gs.best_params_["logisticregression__C"])


def evaluate(X, y, folds: int = 5, C=1.0, seed: int = 0,
             return_confusion: bool = False, n_jobs: int = 1) -> dict:
    """Train/test the linear readout.

    folds >= 2 : stratified k-fold CV -> mean/std test accuracy
    folds == 1 : single stratified 80/20 split (fast, no error bar)
    """
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y)
    if folds >= 2:
        splitter = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        splits = list(splitter.split(X, y))
    else:
        idx = np.arange(len(y))
        tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=seed)
        splits = [(tr, te)]

    test_acc, train_acc, chosen = [], [], []
    labels = np.unique(y)
    cm = np.zeros((len(labels), len(labels)), dtype=np.int64)
    for tr, te in splits:
        clf, c_used = fit_readout(X[tr], y[tr], C=C, seed=seed, n_jobs=n_jobs)
        chosen.append(c_used)
        train_acc.append(clf.score(X[tr], y[tr]))
        pred = clf.predict(X[te])
        test_acc.append(float(np.mean(pred == y[te])))
        if return_confusion:
            cm += confusion_matrix(y[te], pred, labels=labels)

    out = {
        "test_acc_mean": float(np.mean(test_acc)),
        "test_acc_std": float(np.std(test_acc)),
        "train_acc_mean": float(np.mean(train_acc)),
        "folds": len(splits),
        "n_samples": int(len(y)),
        "n_features": int(X.shape[1]),
        "C_median": float(np.median(chosen)),
    }
    if return_confusion:
        out["confusion"] = cm
    return out
