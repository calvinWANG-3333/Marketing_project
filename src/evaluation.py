"""
Validation for steps 4 to 6.

* the shared split (Shane's) and frozen folds inside train
* out-of-fold predictions for the three tasks: A click, B buy with ads, C buy without ads
* the uplift metrics every feature and model decision is judged on
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src import config, features


# 1. data with the shared split

def load_modelling_data():
    """Clean data + Shane's split column (train / evaluation), sorted by customer_id."""
    clean = pd.read_csv(config.CLEAN_FILE)
    split = pd.read_csv(config.SPLIT_FILE)
    data = clean.merge(split, on=config.ID_COL, how="left", validate="one_to_one")
    if data["split"].isna().any():
        raise ValueError("some shoppers are missing from the split file")
    return data.sort_values(config.ID_COL).reset_index(drop=True)


# 2. frozen folds inside train

def make_folds(train, seeds=config.FOLD_SEEDS):
    """
    5 folds of the train rows, stratified on arm x converted, repeated once per seed.
    Every fold keeps the same mix of retargeted / control and buyers / non-buyers.
    """
    strata = train[config.TREATMENT_COL].astype(str) + "_" + train["converted"].astype(str)
    folds = pd.DataFrame({config.ID_COL: train[config.ID_COL].to_numpy()})
    for repeat, seed in enumerate(seeds, start=1):
        splitter = StratifiedKFold(n_splits=config.N_FOLDS, shuffle=True, random_state=seed)
        fold = np.zeros(len(train), dtype=int)
        for k, (_, held_out) in enumerate(splitter.split(train, strata)):
            fold[held_out] = k
        folds[f"fold_r{repeat}"] = fold
    return folds


def fold_columns(df):
    return [col for col in df.columns if col.startswith("fold_r")]


# 3. the two fixed models used while choosing features (step 4 changes features, never these)

def fixed_model(columns, kind):
    """Default logistic regression (linear) or a default shallow XGBoost (tree), behind the encoder."""
    encoder = features.make_preprocessor(columns, kind)
    if kind == "linear":
        model = LogisticRegression(C=1.0, max_iter=5000)
    else:
        model = XGBClassifier(
            n_estimators=300,
            max_depth=3,
            learning_rate=0.05,
            tree_method="hist",
            n_jobs=4,
            random_state=config.SEED,
            eval_metric="logloss",
        )
    return Pipeline([("encode", encoder), ("model", model)])


# 4. out-of-fold predictions

TASKS = {
    # task: which arm it learns from, which outcome it predicts
    "A_click": {"arm": 1, "target": "clicked"},
    "B_buy_with_ads": {"arm": 1, "target": "converted"},
    "C_buy_without_ads": {"arm": 0, "target": "converted"},
}


def oof_predictions(train, fold, columns, kind, model_maker=fixed_model):
    """
    Out-of-fold probability from A, B and C for every train row.
    Each model learns from its own arm in the other 4 folds, then scores EVERY row of the held-out fold,
    both arms. That's what lets us read uplift = B - C on shoppers no model has seen.
    """
    X = features.build_features(train, columns)
    preds = pd.DataFrame(index=train.index, columns=list(TASKS), dtype=float)
    for k in np.unique(fold):
        held_out = fold == k
        for task, spec in TASKS.items():
            fit_rows = ~held_out & (train[config.TREATMENT_COL] == spec["arm"]).to_numpy()
            model = model_maker(list(X.columns), kind)
            model.fit(X[fit_rows], train.loc[fit_rows, spec["target"]])
            preds.loc[held_out, task] = model.predict_proba(X[held_out])[:, 1]
    return preds


def oof_task(train, fold, task, columns, make_model):
    """
    Out-of-fold probability for ONE task (step 5 onwards: every task gets its own tuned model).
    make_model() returns a fresh, unfitted pipeline. It learns from its own arm in the other folds
    and scores every row of the held-out fold, both arms.
    """
    spec = TASKS[task]
    X = features.build_features(train, columns)
    in_arm = (train[config.TREATMENT_COL] == spec["arm"]).to_numpy()
    pred = np.zeros(len(train))
    for k in np.unique(fold):
        held_out = fold == k
        fit_rows = ~held_out & in_arm
        model = make_model()
        model.fit(X[fit_rows], train.loc[fit_rows, spec["target"]])
        pred[held_out] = model.predict_proba(X[held_out])[:, 1]
    return pred


def task_rows(train, task):
    """The rows a task is judged on: its own arm (clicks and buys with ads: retargeted; buys without: control)."""
    return (train[config.TREATMENT_COL] == TASKS[task]["arm"]).to_numpy()


def top_share_lift(y, p, share=0.10):
    """How much richer in positives the top `share` by score is, vs everyone (1 = no better than random)."""
    n_top = int(round(share * len(p)))
    order = np.argsort(-p, kind="stable")[:n_top]
    return y[order].mean() / y.mean()


def classification_scores(y, p):
    """The usual scores for one task, on its own rows."""
    return {
        "auc": roc_auc_score(y, p),
        "pr_auc": average_precision_score(y, p),
        "logloss": log_loss(y, p),
        "brier": brier_score_loss(y, p),
        "top10_lift": top_share_lift(y, p),
    }


# 5. uplift metrics

CUTOFFS = np.round(np.arange(0.05, 1.0001, 0.05), 2)    # target the top 5%, 10%, ..., 100%


def rank_order(score, ids):
    """Highest score first; the customer id breaks ties so the order never depends on row order."""
    return np.lexsort((ids, -score))


def uplift_curve(y, t, score, ids, cutoffs=CUTOFFS):
    """
    Estimated incremental orders if we retarget the top share c of shoppers ranked by score.
    Inside the top group the two randomized arms give the uplift; uplift x group size = incremental orders.
    """
    order = rank_order(score, ids)
    y = y[order]
    t = t[order]
    curve = []
    for c in cutoffs:
        k = max(int(round(c * len(y))), 1)
        top_y = y[:k]
        top_t = t[:k]
        uplift = top_y[top_t == 1].mean() - top_y[top_t == 0].mean()
        curve.append(uplift * k)
    return np.array(curve)


def auuc_gain(y, t, score, ids):
    """
    Area between the uplift curve and random targeting, in incremental orders per 1,000 shoppers.
    0 = no better than picking shoppers at random; higher = the persuadables come first.
    """
    curve = uplift_curve(y, t, score, ids)
    random_line = curve[-1] * CUTOFFS      # a random c% of shoppers carries c% of the total effect
    return (curve - random_line).mean() * 1000 / len(y)


def uplift_curve_table(y, t, score, ids):
    """The uplift curve per 1,000 shoppers next to random targeting, for charts."""
    curve = uplift_curve(y, t, score, ids) * 1000 / len(y)
    return pd.DataFrame({
        "share_targeted": CUTOFFS,
        "model": curve,
        "random": curve[-1] * CUTOFFS,
    })


def top_share(score, ids, share):
    """True for the top `share` of shoppers by score (ties broken by id, like Shane's evaluator)."""
    n_target = int(round(share * len(score)))
    target = np.zeros(len(score), dtype=bool)
    target[rank_order(score, ids)[:n_target]] = True
    return target


def policy_value(y, t, target):
    """
    Shane's policy metric: net EUR per 1,000 shoppers when we retarget the `target` group.
    coverage x (margin x uplift inside the group - cost per shopper)
    """
    coverage = target.mean()
    uplift = y[target & (t == 1)].mean() - y[target & (t == 0)].mean()
    return 1000 * coverage * (config.MARGIN_PER_ORDER * uplift - config.COST_PER_SHOPPER)


# 6. comparing feature sets

METRICS = ["A_auc", "A_logloss", "B_auc", "B_logloss", "C_auc", "C_logloss", "auuc_gain", "value_eur_per_1000"]


def compare_to(results, reference):
    """
    Every config minus the reference config, repetition by repetition (same folds, so the
    comparison is paired), then averaged. auuc_wins = in how many repetitions the uplift ranking improved.
    """
    rows = []
    for kind, kind_results in results.groupby("kind", sort=False):
        ref = kind_results[kind_results["config"] == reference].set_index("repeat")[METRICS]
        for label, part in kind_results.groupby("config", sort=False):
            delta = part.set_index("repeat")[METRICS] - ref
            row = {"kind": kind, "config": label, "n_columns": part["n_columns"].iloc[0]}
            row.update(delta.mean().add_prefix("d_").to_dict())
            row["auuc_wins"] = int((delta["auuc_gain"] > 0).sum())
            rows.append(row)
    return pd.DataFrame(rows)


def passes_rule(delta_row, threshold, n_repeats, tolerance=0.0005):
    """
    The adoption rule, written before any candidate was run:
    * uplift ranking: average AUUC gain improves by at least `threshold`, and in every repetition
    * fit: neither B's nor C's log loss gets worse by more than `tolerance`
    """
    better_uplift = delta_row["d_auuc_gain"] >= threshold and delta_row["auuc_wins"] == n_repeats
    fit_ok = delta_row["d_B_logloss"] <= tolerance and delta_row["d_C_logloss"] <= tolerance
    return bool(better_uplift and fit_ok)


# 7. one call scores a feature set on every repetition

def evaluate_columns(train, columns, kind, label, model_maker=fixed_model):
    """
    All metrics for one feature set, one row per CV repetition.
    `train` must hold the fold_r* columns (merge the folds file in first).
    """
    y = train["converted"].to_numpy()
    t = train[config.TREATMENT_COL].to_numpy()
    ids = train[config.ID_COL].to_numpy()
    treated = t == 1
    control = t == 0
    no_card_share = (train["breuninger_card"] == 0).mean()   # same spend as Shane's no-card rule

    rows = []
    for fold_col in fold_columns(train):
        preds = oof_predictions(train, train[fold_col].to_numpy(), columns, kind, model_maker)
        p_click = preds["A_click"].to_numpy()
        p_with = preds["B_buy_with_ads"].to_numpy()
        p_without = preds["C_buy_without_ads"].to_numpy()
        uplift = p_with - p_without
        rows.append({
            "config": label,
            "kind": kind,
            "repeat": fold_col,
            "n_columns": len(columns),
            "A_auc": roc_auc_score(train.loc[treated, "clicked"], p_click[treated]),
            "A_logloss": log_loss(train.loc[treated, "clicked"], p_click[treated]),
            "B_auc": roc_auc_score(y[treated], p_with[treated]),
            "B_logloss": log_loss(y[treated], p_with[treated]),
            "C_auc": roc_auc_score(y[control], p_without[control]),
            "C_logloss": log_loss(y[control], p_without[control]),
            "auuc_gain": auuc_gain(y, t, uplift, ids),
            "value_eur_per_1000": policy_value(y, t, top_share(uplift, ids, no_card_share)),
        })
    return pd.DataFrame(rows)
