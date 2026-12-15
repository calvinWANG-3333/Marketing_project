"""
The five model families of step 5, in one place.

* make_model(): the whole pipeline (encoder + model) for a family, so every notebook builds models the same way
* STARTING_PARAMS: a sensible first try for each family, before any tuning
* suggest_params(): the ranges Optuna explores when tuning
* the tuned settings are saved to outputs/models/best_params.json and read back with load_best_params()
"""

import json

import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import log_loss
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src import config, evaluation, features


# 1. the families, simplest first (ties in a comparison go to the one higher up this list)
FAMILIES = ["logistic", "tree", "poly_l1", "forest", "xgboost"]

FAMILY_NAMES = {
    "logistic": "Logistic regression",
    "tree": "Decision tree",
    "poly_l1": "L1 logistic + degree-2 terms",
    "forest": "Random forest",
    "xgboost": "XGBoost",
}

# which feature set each family gets (decided in step 4)
KIND = {
    "logistic": "linear",
    "poly_l1": "linear",
    "tree": "tree",
    "forest": "tree",
    "xgboost": "tree",
}

PARAMS_FILE = config.ROOT / "outputs" / "models" / "best_params.json"


def feature_columns(family):
    return features.FEATURES_LINEAR if KIND[family] == "linear" else features.FEATURES_TREE


# 2. a sensible first try per family (not tuned)
STARTING_PARAMS = {
    "logistic": {"C": 1.0},
    "tree": {"max_depth": 5, "min_samples_leaf": 50},
    "poly_l1": {"C": 0.1},
    "forest": {"max_depth": 10, "min_samples_leaf": 20, "max_features": 0.5},
    "xgboost": {"n_estimators": 300, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 1,
                "subsample": 1.0, "colsample_bytree": 1.0, "reg_lambda": 1.0},
}


# 3. the search space for each family
def suggest_params(trial, family):
    """What Optuna is allowed to try. Log scale for anything that spans orders of magnitude."""
    if family == "logistic":
        return {"C": trial.suggest_float("C", 1e-3, 10, log=True)}
    if family == "poly_l1":
        # ~400 columns after the squares and products: only strong L1 makes sense (and C above 0.3 fits very slowly)
        return {"C": trial.suggest_float("C", 1e-3, 0.3, log=True)}
    if family == "tree":
        return {
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 10, 400, log=True),
        }
    if family == "forest":
        return {
            "max_depth": trial.suggest_int("max_depth", 3, 20),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 5, 200, log=True),
            "max_features": trial.suggest_float("max_features", 0.2, 0.8),
        }
    return {
        "n_estimators": trial.suggest_int("n_estimators", 100, 800, step=50),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
        "max_depth": trial.suggest_int("max_depth", 2, 6),
        "min_child_weight": trial.suggest_float("min_child_weight", 1, 50, log=True),
        "subsample": trial.suggest_float("subsample", 0.5, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.4, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 0.1, 50, log=True),
    }


# 4. building one model

# scikit-learn 1.8 moved the L1 switch from penalty="l1" to l1_ratio=1. Works on both old and new versions
NEW_PENALTY_API = LogisticRegression().get_params()["penalty"] == "deprecated"


def l1_logistic(C):
    # liblinear shuffles the rows while it solves: without a fixed random_state the 4th decimal changes run to run
    if NEW_PENALTY_API:
        return LogisticRegression(l1_ratio=1.0, solver="liblinear", C=C, max_iter=5000, random_state=config.SEED)
    return LogisticRegression(penalty="l1", solver="liblinear", C=C, max_iter=5000, random_state=config.SEED)


def make_estimator(family, params):
    """The model itself, without the encoder."""
    if family == "logistic":
        return LogisticRegression(C=params["C"], max_iter=5000)
    if family == "poly_l1":
        return l1_logistic(params["C"])
    if family == "tree":
        return DecisionTreeClassifier(random_state=config.SEED, **params)
    if family == "forest":
        return RandomForestClassifier(n_estimators=300, n_jobs=-1, random_state=config.SEED, **params)
    return XGBClassifier(tree_method="hist", n_jobs=4, random_state=config.SEED, eval_metric="logloss", **params)


def make_model(family, params, calibrated=False):
    """
    Encoder + model for one family. Columns come from the step 4 feature sets.
    poly_l1 adds every square and pairwise product of the encoded columns, then lets L1 keep the useful ones.
    calibrated=True wraps the model in a sigmoid (Platt) calibration fitted on 3 inner folds.
    """
    columns = feature_columns(family)
    encoder = features.make_preprocessor(columns, KIND[family])
    estimator = make_estimator(family, params)
    if calibrated:
        estimator = CalibratedClassifierCV(estimator, method="sigmoid", cv=3)

    steps = [("encode", encoder)]
    if family == "poly_l1":
        steps.append(("pairs", PolynomialFeatures(degree=2, include_bias=False)))
        steps.append(("rescale", StandardScaler()))    # so L1 treats every product on the same scale
    steps.append(("model", estimator))
    return Pipeline(steps)


# 5. tuning one family on one task
def tune(train, fold, task, family, n_trials):
    """
    Optuna search for one family on one task.
    Score = log loss on the task's own arm, out-of-fold on `fold` (the first seed).
    The first trial is the starting point, so tuning can only match or beat it on these folds.
    Folds are scored one by one and a clearly bad setting is stopped early (median pruner).
    """
    import optuna    # only needed when tuning, so reading the saved results works without it

    columns = feature_columns(family)
    X = features.build_features(train, columns)
    y = train[evaluation.TASKS[task]["target"]].to_numpy()
    in_arm = evaluation.task_rows(train, task)

    def objective(trial):
        params = suggest_params(trial, family)
        losses = []
        for k in np.unique(fold):
            fit_rows = (fold != k) & in_arm
            test_rows = (fold == k) & in_arm
            model = make_model(family, params)
            model.fit(X[fit_rows], y[fit_rows])
            losses.append(log_loss(y[test_rows], model.predict_proba(X[test_rows])[:, 1]))
            trial.report(float(np.mean(losses)), step=int(k))
            if trial.should_prune():
                raise optuna.TrialPruned()
        return float(np.mean(losses))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=config.SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=8),
    )
    study.enqueue_trial(STARTING_PARAMS[family])
    study.optimize(objective, n_trials=n_trials)
    return study


# 6. saving / loading the tuned settings
def save_best_params(best_params):
    """best_params: {task: {family: {"params": {...}, "calibrated": bool}}}"""
    PARAMS_FILE.parent.mkdir(parents=True, exist_ok=True)
    PARAMS_FILE.write_text(json.dumps(best_params, indent=2))
    return PARAMS_FILE


def load_best_params():
    return json.loads(PARAMS_FILE.read_text())
