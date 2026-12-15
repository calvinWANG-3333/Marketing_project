"""
Uplift learners for step 6. Every learner gives an out-of-fold uplift for every train shopper.

* T-learner: two models, one per arm. uplift = B - C (step 5, read back from outputs/models)
* S-learner: one model for both arms, the arm is just another column. uplift = f(x, ad) - f(x, no ad)
* X-learner: fill in the side we never saw for every shopper with the T-learner models,
  learn that effect directly, then blend the two arms (weighted towards the side that borrows the big arm)
* transformed outcome: rescale the outcome so that its average IS the effect, then one regression learns it

Plus the uncertainty tools: bootstrap for AUUC gain, and the observed uplift of any group with a 95% interval.
"""

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier, XGBRegressor

from src import config, evaluation, features, models


# 1. columns

# every column any model here needs. Pipelines pick their own columns by name, so one frame serves all
ALL_COLUMNS = list(dict.fromkeys(features.FEATURES_TREE + features.FEATURES_LINEAR))

# the S-learner sees the tree set plus the arm itself
S_COLUMNS = features.FEATURES_TREE + [config.TREATMENT_COL]


def model_frame(df):
    """Every feature column (derived ones included). The arm is NOT in here, check_no_leak makes sure of that."""
    return features.build_features(df, ALL_COLUMNS)


# 2. the effect model (X-learner second stage, transformed outcome)

# fixed and cautious on purpose: the targets here are noisy (an imputed effect, a rescaled 0/1),
# so big leaves (min_child_weight 50) and shallow trees keep it from chasing noise
EFFECT_PARAMS = {
    "n_estimators": 300,
    "learning_rate": 0.03,
    "max_depth": 3,
    "min_child_weight": 50,
    "subsample": 0.8,
    "colsample_bytree": 0.8,
    "reg_lambda": 10.0,
}


def effect_model():
    encoder = features.make_preprocessor(features.FEATURES_TREE, "tree")
    regressor = XGBRegressor(tree_method="hist", n_jobs=4, random_state=config.SEED, **EFFECT_PARAMS)
    return Pipeline([("encode", encoder), ("model", regressor)])


# 3. S-learner

def make_s_model(params):
    encoder = features.make_preprocessor(S_COLUMNS, "tree")
    classifier = XGBClassifier(tree_method="hist", n_jobs=4, random_state=config.SEED, eval_metric="logloss", **params)
    return Pipeline([("encode", encoder), ("model", classifier)])


def with_arm(X, arm):
    """The same shoppers, with the arm column set to `arm` (an array, or 1 / 0 for everyone)."""
    X = X.copy()
    X[config.TREATMENT_COL] = arm
    return X


def tune_s_learner(train, fold, n_trials):
    """Optuna for the S-learner: log loss of 'converted' on all train shoppers, out-of-fold on `fold`."""
    import optuna

    X = model_frame(train)
    t = train[config.TREATMENT_COL].to_numpy()
    y = train["converted"].to_numpy()

    def objective(trial):
        params = models.suggest_params(trial, "xgboost")
        losses = []
        for k in np.unique(fold):
            fit_rows = fold != k
            test_rows = fold == k
            model = make_s_model(params)
            model.fit(with_arm(X[fit_rows], t[fit_rows]), y[fit_rows])
            pred = model.predict_proba(with_arm(X[test_rows], t[test_rows]))[:, 1]
            losses.append(log_loss(y[test_rows], pred))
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
    study.enqueue_trial(models.STARTING_PARAMS["xgboost"])
    study.optimize(objective, n_trials=n_trials)
    return study


def s_learner_oof(train, fold, params):
    """One model on both arms; each held-out shopper is scored twice: with the ad and without."""
    X = model_frame(train)
    t = train[config.TREATMENT_COL].to_numpy()
    y = train["converted"].to_numpy()
    uplift = np.zeros(len(train))
    for k in np.unique(fold):
        held_out = fold == k
        model = make_s_model(params)
        model.fit(with_arm(X[~held_out], t[~held_out]), y[~held_out])
        p_with = model.predict_proba(with_arm(X[held_out], 1))[:, 1]
        p_without = model.predict_proba(with_arm(X[held_out], 0))[:, 1]
        uplift[held_out] = p_with - p_without
    return uplift


# 4. X-learner

def x_learner_oof(train, fold, make_b, make_c):
    """
    For each held-out fold k:
    1. inside the other folds, out-of-fold B and C (the inner folds are the outer folds),
       so no shopper's imputed effect comes from a model that saw that shopper
    2. imputed effect: retargeted shopper = what they did - C(x). Control shopper = B(x) - what they did
    3. one effect model per arm, then blend: e x tau_control + (1 - e) x tau_retargeted, e = share retargeted (~0.70).
       tau_control is built from B, which learned from the big arm, so it gets the big weight
    make_b / make_c return fresh, unfitted pipelines (the step 5 choices).
    """
    X = model_frame(train)
    t = train[config.TREATMENT_COL].to_numpy()
    y = train["converted"].to_numpy()
    treated = t == 1
    control = t == 0
    uplift = np.zeros(len(train))

    for k in np.unique(fold):
        held_out = fold == k
        inner = ~held_out

        # 1. honest B and C predictions for the inner rows
        mu_with = np.zeros(len(train))
        mu_without = np.zeros(len(train))
        for j in np.unique(fold[inner]):
            part = fold == j
            fit_rows = inner & ~part
            model_b = make_b().fit(X[fit_rows & treated], y[fit_rows & treated])
            model_c = make_c().fit(X[fit_rows & control], y[fit_rows & control])
            mu_with[part] = model_b.predict_proba(X[part])[:, 1]
            mu_without[part] = model_c.predict_proba(X[part])[:, 1]

        # 2. imputed effects, each arm against the model of the other arm
        effect_treated = y - mu_without
        effect_control = mu_with - y

        # 3. learn the effect in each arm, blend
        tau_treated = effect_model().fit(X[inner & treated], effect_treated[inner & treated])
        tau_control = effect_model().fit(X[inner & control], effect_control[inner & control])
        e = treated[inner].mean()
        uplift[held_out] = e * tau_control.predict(X[held_out]) + (1 - e) * tau_treated.predict(X[held_out])
    return uplift


# 5. transformed outcome

def transformed_outcome_oof(train, fold):
    """
    y* = y x (t - e) / (e x (1 - e)). In a randomised test the average of y* in any group equals the uplift
    of that group, so one regression on y* predicts uplift directly. Unbiased but very noisy.
    """
    X = model_frame(train)
    t = train[config.TREATMENT_COL].to_numpy()
    y = train["converted"].to_numpy()
    uplift = np.zeros(len(train))
    for k in np.unique(fold):
        held_out = fold == k
        e = t[~held_out].mean()
        y_star = y * (t - e) / (e * (1 - e))
        model = effect_model().fit(X[~held_out], y_star[~held_out])
        uplift[held_out] = model.predict(X[held_out])
    return uplift


# 6. uncertainty

def bootstrap_auuc(y, t, ids, scores, n_boot=1000, seed=config.SEED):
    """
    AUUC gain of every score on n_boot resamples of the shoppers (same resample for every score,
    so differences between scores are paired). scores: name -> uplift array. One row per resample.
    """
    rng = np.random.default_rng(seed)
    n = len(y)
    rows = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        rows.append({name: evaluation.auuc_gain(y[pick], t[pick], score[pick], ids[pick])
                     for name, score in scores.items()})
    return pd.DataFrame(rows)


def observed_uplift(y, t, groups, order=None):
    """
    Per group: buy rate with ads, without ads, the gap (= observed uplift) and its 95% interval
    (normal approximation for a difference of two rates). groups: one label per shopper.
    """
    labels = order if order is not None else sorted(pd.unique(groups))
    rows = []
    for label in labels:
        in_group = groups == label
        y_with = y[in_group & (t == 1)]
        y_without = y[in_group & (t == 0)]
        rate_with = y_with.mean()
        rate_without = y_without.mean()
        se = np.sqrt(rate_with * (1 - rate_with) / len(y_with) + rate_without * (1 - rate_without) / len(y_without))
        uplift = rate_with - rate_without
        rows.append({
            "group": label,
            "shoppers": int(in_group.sum()),
            "retargeted": len(y_with),
            "control": len(y_without),
            "rate_with_ads": rate_with,
            "rate_without_ads": rate_without,
            "uplift": uplift,
            "low": uplift - 1.96 * se,
            "high": uplift + 1.96 * se,
        })
    return pd.DataFrame(rows)
