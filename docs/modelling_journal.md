M O D E L L I N G · J O U R N A L

# EVERY DECISION. WITH ITS EVIDENCE.

One entry per decision in the modelling pipeline (steps 4 to 7): what changed, why, the numbers behind it, and what was tested and left alone. Newest step at the bottom.

Owner: Calvin Wang (modelling and data pipeline). Numbers come from the notebooks, nothing is typed by hand twice: every figure below can be traced to a table in outputs/tables/.

## VALIDATION DESIGN · FIXED FOR STEPS 4 TO 6

| Piece | Setting | Where |
|---|---|---|
| Split | Shane's policy evaluation split: 14,001 train / 5,999 evaluation, 30% of each arm held out | outputs/experiment_validation/policy_evaluation_split.csv |
| Rule for the evaluation rows | never used to fit, tune or choose anything. Scored once, at the end, by Shane's evaluator | |
| Folds | 5 folds inside train, stratified on arm x converted, seeds 42 / 43 / 44 | data/processed/folds.csv |
| Confirmation folds | same recipe, seeds 101 / 102 / 103. Only used to re-check a lead before acting on it. Rebuilt from the seeds, not saved | src/config.py · CONFIRM_SEEDS |
| Models | A: clicked, retargeted arm. B: converted, retargeted arm. C: converted, control arm. Uplift = B - C | src/evaluation.py · TASKS |
| Out-of-fold | each model learns on its own arm in 4 folds and scores every shopper of the 5th, both arms | src/evaluation.py · oof_predictions |
| Decision metric | auuc_gain: extra orders per 1,000 shoppers above random targeting, averaged over the top 5%, 10%, ..., 100% | src/evaluation.py · auuc_gain |
| Guard rail | out-of-fold log loss of B and C | |
| Context | A / B / C AUC, Shane's net EUR per 1,000 at the no-card spend (74.2% targeted) | src/evaluation.py · policy_value |

### The adoption rule, written before the first experiment

A change is adopted only if, compared with the current set on the same folds, seed by seed:

1. auuc_gain improves on average by more than the noise (SD of the baseline across the 3 seeds: 0.29 linear, 0.96 tree)
2. auuc_gain improves on all 3 seeds
3. neither B's nor C's log loss gets worse by more than 0.0005

House rules: hygiene changes only have to not hurt the fit. A group or a column is dropped only if dropping it passes the rule. One change at a time. Leave-one-feature-out runs ~20 tests per model kind, so a pass there is a lead and must pass again on the confirmation folds.

### What is NOT used to choose features

Shane's Holm-corrected subgroup tests and the EDA both use all 20,000 shoppers, evaluation rows included. They explain the data; they don't pick features. Every feature decision below comes from out-of-fold scores on the train split only.

## STEP 4 · FEATURE ENGINEERING · 14 DEC 2026

Notebook: [03_features.ipynb](../notebooks/03_features.ipynb) · all runs: outputs/tables/fe_experiments.csv · every change with its verdict: outputs/tables/fe_decisions.csv

Fixed models while choosing features (only the columns change, never these):
* linear: LogisticRegression(C=1, max_iter=5000), text columns one-hot with the first level dropped, numbers standardised, encoders fitted inside each fold
* tree: XGBClassifier(n_estimators=300, max_depth=3, learning_rate=0.05, tree_method="hist", n_jobs=4, random_state=42), one dummy per level, numbers as they are

### Baseline · raw 21 features

| Model | A AUC | B AUC | C AUC | auuc_gain | SD across seeds | EUR per 1,000 |
|---|---|---|---|---|---|---|
| Logistic regression | 0.750 | 0.707 | 0.838 | 10.99 | 0.29 | 730 |
| XGBoost | 0.768 | 0.714 | 0.814 | 10.18 | 0.96 | 657 |

XGBoost sorts clickers and buyers better and still ranks uplift worse: the weaker side of B - C decides, and that's C, learning from ~3,400 control shoppers and ~360 buyers.

### Decisions

| # | Change | Linear set | Tree set | Evidence (paired, mean of 3 seeds) |
|---|---|---|---|---|
| 1 | customer_type -> is_returning | adopted | n/a | +0.01, same information, cleaner 0/1 |
| 2 | drop time_on_site_min (r = 0.965 with pages_viewed) | adopted | rejected | linear +0.18, both log losses better. Tree -0.92, 1 of 3 seeds, C log loss +0.0009 |
| 3 | cart_value -> log(1 + cart_value) (skew 3.64) | adopted | n/a | +0.35 on all 3 seeds |
| 4 | drop exact copies customer_type, cart_abandoned | n/a | adopted | identical scores to the 4th decimal |
| | hygiene, linear, all of 1-3 | adopted | | +0.45 on all 3 seeds, value +EUR 84 per 1,000 |
| 5 | drop any of the 5 feature groups | none dropped | none dropped | no group passes. Linear without context +0.95 on all 3 seeds, but B / C log loss +0.0007 / +0.0006: stopped by the guard rail |
| 6 | drop category | adopted | kept | lead +1.00 (3 of 3, both log losses better), confirmed on fresh folds +0.50 (3 of 3, both log losses better). Tree: +0.06 |
| 7 | drop age | kept | kept | lead +0.42 (3 of 3), not confirmed on fresh folds: +0.08, 2 of 3 |
| 8 | add loyalty_score | rejected | rejected | linear +0.03. Tree +0.70 on 3 of 3, under the tree noise (0.96) |
| 9 | add owned_channel | rejected | rejected | +0.01 / -0.58 |
| 10 | add EUR per cart item | rejected | rejected | +0.02 / -0.38 |
| 11 | add momentum (sessions_per_day, recent_visit) | rejected | rejected | -0.54 / +0.21. Click AUC +0.0023 for linear |
| 12 | add sale_premium | rejected | rejected | +0.00 / -0.40 |
| 13 | add minutes_per_page | rejected | rejected | -0.26 / -1.05 |

### Result

| Set | Columns | auuc_gain | B log loss | C log loss | EUR per 1,000 at the no-card spend |
|---|---|---|---|---|---|
| Linear, raw 21 | 21 | 10.99 | 0.3739 | 0.2611 | 730 |
| Linear, final | 19 | 12.44 (+1.45, all 3 seeds) | 0.3731 | 0.2597 | 850 |
| Tree, raw 21 | 21 | 10.18 | 0.3723 | 0.2765 | 657 |
| Tree, final | 19 | 10.18 (identical by construction) | 0.3723 | 0.2765 | 657 |

Final lists live in src/features.py (FEATURES_LINEAR, FEATURES_TREE). The notebook checks they match.
* linear: gender, age, is_returning, breuninger_card, past_orders_12m, return_rate, newsletter, app_user, near_store, device, traffic_source, brand_tier, sale_items_viewed, sessions_7d, pages_viewed, days_since_last_visit, cart_abandoned, cart_items, log_cart_value
* tree: gender, age, breuninger_card, past_orders_12m, return_rate, newsletter, app_user, near_store, device, traffic_source, category, brand_tier, sale_items_viewed, sessions_7d, pages_viewed, time_on_site_min, days_since_last_visit, cart_items, cart_value

### Noted, not acted on

* Why category hurts the logistic T-learner: 5 dummies fitted separately in B and in C. C's are noisy (small arm) and the noise shows up as fake uplift differences between categories. It also explains the "context" result in the group ablation.
* traffic_source: dropping it would help the ranking (+0.54, 3 of 3) but costs C +0.0023 log loss. It tells C who comes back and buys anyway. Kept: the guard rail doing its job.
* momentum lifts the click model and lowers the uplift ranking. Same lesson as the click-based policy in step 3: who clicks is not who the ad moves.
* VIF on the final linear set: log_cart_value 34.3 and cart_abandoned 25.1, both from the switch-plus-size pair (r = 0.97, VIF 3.5 for the size column among carts). Predictions unaffected; read the two coefficients together as the cart effect.
* The linear uplift curve (first seed) peaks at 75% targeted (43.7 extra orders per 1,000) and falls to 36.6 at 100%: the bottom of the ranking looks like sleeping dogs. To check in step 6 with intervals.
* At the no-card spend the final linear model and the no-card rule pick almost the same shoppers (43.7 vs 42.9 extra orders per 1,000). The model's edge is the choice of spend, which is step 7.
* Leads for the tuned XGBoost in step 5: add loyalty_score (+0.70), drop device (+0.45).

### Reproducibility

* same folds file (md5 7ca2a2e1...) and the same uplift curves to the last decimal with scikit-learn 1.5.2 / pandas 2.2 and scikit-learn 1.9 / pandas 3
* xgboost pinned to 3.4.1 in requirements.txt: XGBoost results can move between versions

## STEP 5 · CLICK AND CONVERSION MODELS

Next. Imports FEATURES_LINEAR / FEATURES_TREE and folds.csv. First job: close the XGBoost gap on model C (tuning for a small arm with a rare outcome).
