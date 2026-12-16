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

## STEP 5 · CLICK AND CONVERSION MODELS · 15 DEC 2026

Notebook: [04_models.ipynb](../notebooks/04_models.ipynb) · tuned settings and the final choice: outputs/models/best_params.json · out-of-fold predictions: outputs/models/oof_predictions.csv · every score: outputs/models/model_scores.csv

### Set-up, written down before the run

| Piece | Setting |
|---|---|
| Families | logistic regression (L2), decision tree, L1 logistic on all squares and pairwise products of the encoded columns, random forest (300 trees), XGBoost. Linear families get FEATURES_LINEAR, tree families FEATURES_TREE |
| Starting point | models.STARTING_PARAMS: a sensible first try per family |
| Tuning | Optuna, TPE sampler (seed 42), median pruner, trial 0 = the starting point. Objective: out-of-fold log loss on the task's own arm, on the seed 42 folds only. Trials: logistic 30, tree 40, L1 + degree 2 20, forest 30, XGBoost 60 |
| Comparison | out-of-fold on the seed 43 and 44 folds, which tuning never saw |
| Version rule | tuned replaces starting only if log loss is lower on both comparison seeds; same for the sigmoid-calibrated version of the tree families |
| p_click | lowest log loss on A; within 0.0005 the simpler family wins (logistic < tree < L1 + degree 2 < forest < XGBoost) |
| p_convert_treated / p_convert_control | chosen as one pair on AUUC gain of B - C. Candidates: 5 same-family pairs + best B with best C. Within 0.29 (step 4 noise) of the best, the simpler pair wins |
| No class weights, no resampling | they distort the probabilities, and uplift is a difference of probabilities |

Why log loss for tuning and not AUUC: AUUC moved by 0.3 to 1.0 between seeds in step 4. Tuning on it would fit noise. If each probability is honest, their difference is honest.

### Results (mean of the two comparison seeds)

| Task | Best family | AUC | PR-AUC | Top-10% lift | Log loss | No skill |
|---|---|---|---|---|---|---|
| A · clicks (retargeted) | L1 logistic + degree 2 | 0.775 | 0.387 | 3.7 | 0.2839 | 0.3406 |
| B · buys with ads (retargeted) | XGBoost | 0.720 | 0.314 | 2.7 | 0.3693 | 0.4086 |
| C · buys without ads (control) | Logistic regression | 0.840 | 0.382 | 4.0 | 0.2595 | 0.3367 |

* Every tuned version beat its starting point on both comparison seeds (15 of 15). Calibration won once (decision tree, B). Every chosen model is within 1 point of the diagonal on average (calibration gap A 0.9, B 0.8, C 0.7).
* Biggest tuning gains: the decision tree (C: 0.395 -> 0.275, depth 5 -> 3; the untuned tree was worse than no skill on C) and XGBoost on C (0.2795 -> 0.2640 with depth 2, min_child_weight 8, subsample 0.54). The step 4 problem, XGBoost trusting small groups of control shoppers, is fixed by making it cautious.
* No ties under the 0.0005 rule: XGBoost 0.0011 behind on A, L1 + degree 2 0.0011 behind on B, XGBoost 0.0031 behind on C.

### Uplift pairs (T-learner preview)

| Pair (B + C) | AUUC gain | EUR per 1,000 at the no-card spend |
|---|---|---|
| XGBoost + logistic · CHOSEN | 14.20 | 799 |
| XGBoost + XGBoost | 13.26 | 723 |
| logistic + logistic | 12.66 | 833 |
| L1 + degree 2, both | 11.37 | 605 |
| tree + tree | 10.28 | 595 |
| forest + forest | 9.80 | 553 |

Only the chosen pair is within the 0.29 noise of the best. The logistic pair makes more euros at the single no-card cut-off, a number that moved by EUR 60-130 between seeds in step 4; the decision metric written down beforehand is AUUC gain. The spend itself is chosen in step 7.

### The CMO's question 1, in one line

Yes, clicks and purchases can be predicted. But 9 of the 10 strongest click drivers (card, email traffic, past orders, open cart, sessions) also predict buying without any ad. The most predictable shoppers are the ones who need the ad least.

### Delivered to Shane

* outputs/models/evaluation_scores.csv: customer_id, p_click, p_convert_treated, p_convert_control for the 5,999 evaluation shoppers (both arms)
* chosen models refitted on their full train arm; the evaluation table given to them had no outcome and no arm column
* checks: 5,999 rows, one per evaluation shopper, nothing missing, all probabilities in [0, 1]. Average predicted uplift 3.90 points (step 3 measured 3.80); 58.9% above the 3.33-point break-even
* the notebook writes the file once; later runs compare against it instead of overwriting

### Reproducibility

* the L1 logistic (liblinear) shuffles rows while solving: random_state is now fixed. Before the fix, p_click moved in the 4th decimal between runs; the whole step was re-run after the fix and every choice stayed the same
* tuning, comparison and the score file are identical run to run, and identical with scikit-learn 1.5.2 / pandas 2.2 and 1.9.1 / pandas 3.0
* optuna pinned to 5.1.0 (only needed with RUN_EXPERIMENTS = True)

## STEP 6 · UPLIFT · 15 DEC 2026

Notebook: [05_uplift.ipynb](../notebooks/05_uplift.ipynb) · out-of-fold uplift of every learner: outputs/models/uplift_oof.csv · tables: outputs/tables/uplift_*.csv

### Set-up, written down before the run

| Piece | Setting |
|---|---|
| Learners | T-learner (step 5 pair: XGBoost B - logistic C, the model behind Shane's file) · S-learner (one XGBoost, arm as a column, tuned with Optuna on the seed 42 folds, 40 trials) · X-learner (step 5 B and C, nested cross-fitting so no imputed effect comes from a model that saw the shopper, second stage = cautious fixed XGBoost regression, blend weighted by the share retargeted) · transformed outcome (y x (t - e) / (e(1 - e)), same fixed regression) |
| Comparison | AUUC gain on the seed 43 and 44 folds. A challenger beats the T-learner only if it is ahead by more than 0.29 on both seeds. Even then Shane's file stays the T-learner |
| Uncertainty | 1,000 bootstrap resamples of the 14,001 train shoppers on seed-averaged out-of-fold predictions, paired across learners · observed uplift of any group with a 95% normal interval |
| Sleeping dogs | a group is called sleeping dogs only if its whole 95% interval is below zero |
| Shopper types | from the T-learner's predictions: persuadables (uplift >= 3.33 pts), sleeping dogs (< 0), in between split by predicted buy-without-ads rate vs the 10.5% average: sure things (above), lost causes (at or below) |

### Which learner

| Learner | AUUC seed 43 | AUUC seed 44 | Seed-averaged, 95% bootstrap | Behind the T-learner in |
|---|---|---|---|---|
| T-learner | 13.97 | 14.44 | 14.6 [10.5, 18.4] | |
| S-learner | 12.05 | 12.77 | 12.7 [9.0, 16.1] | 91% of resamples |
| X-learner | 11.31 | 12.45 | 12.0 [8.4, 15.8] | 98% (difference -2.5 [-4.7, -0.2]) |
| Transformed outcome | 9.80 | 11.56 | 11.5 [7.5, 15.5] | 96% |

No challenger beats the T-learner. The X-learner's edge (borrowing the big arm to fix a weak control-side model) doesn't apply: the control-side model is already the strong part (logistic C, AUC 0.84), and its imputed effects are noisy.

### Does the ranking hold

Ten tenths by predicted uplift, observed uplift from the two arms inside each tenth: rank correlation 0.96. Top tenth +13.5 pts observed (predicted +15.5), bottom tenth -5.6 (predicted -11.6). The order is right; the extremes are too big, as expected for any ranking model. The top 3 tenths are clearly above break-even, tenths 4 to 6 around it, 7 to 10 below.

### Sleeping dogs

* bottom tenth: 28.1% buy with ads vs 33.6% without, -5.6 pts [-10.9, -0.3]. Whole interval below zero: sleeping dogs by the rule. The edge is close to zero and this is one of three groups checked, so "likely", not "proven"
* everyone with a negative prediction (21%): -1.7 pts [-5.0, +1.6], not confirmed as a group, but even the best case is under break-even
* surrogate rule for the worst group: return_rate > 0, last visit within 2.5 days, card holder (1,369 shoppers): -8.8 pts [-14.1, -3.4]

### Four kinds of shopper (train, out-of-fold)

| Type | Share | Observed uplift, 95% | Net EUR per retargeted shopper | Who |
|---|---|---|---|---|
| Persuadables | 59% | +7.1 [+5.8, +8.4] | +1.69 | 62% new customers, 13% card holders, 56% open cart |
| Sure things | 5% | -3.4 [-10.2, +3.4] | -3.04 | card holders, app users, 89% open cart |
| Lost causes | 15% | +1.6 [-0.2, +3.5] | -0.77 | rarely a cart (19%), more luxury browsing (37%) |
| Sleeping dogs | 21% | -1.7 [-5.0, +1.6] | -2.26 | 65% card holders, 0.4% new, 5.4 past orders, last visit 2 days ago |

Business sentence: pay for new customers with a cart, stop paying for loyal card holders who visited this week.

### Rules (surrogate tree, depth 3, 45% of the predicted uplift)

Best group: return_rate = 0, cart over EUR 39, viewed sale items (1,013 shoppers): +13.4 pts observed [+9.9, +16.9]. Every group's observed uplift lands close to its prediction.

### Reproducibility

Seeded everywhere (Optuna TPE, XGBoost, bootstrap). Read back from the saved predictions, every table is identical with scikit-learn 1.5.2 / pandas 2.2 and 1.9.1 / pandas 3.0.

## STEP 7 · TARGETING RULE · 15 DEC 2026

Notebook: [06_targeting.ipynb](../notebooks/06_targeting.ipynb) · the locked rule: outputs/models/targeting_rule.json · tables: outputs/tables/targeting_*.csv · live formulas for the dashboard: outputs/tables/targeting_sensitivity.xlsx · every headline number: [numbers_sheet.md](numbers_sheet.md)

### Set-up, written down before the run

| Piece | Setting |
|---|---|
| Scores | no new model. Uplift = the step 5 T-learner (seed-averaged out-of-fold on train, Shane's file on evaluation). Clicks = model A. The simple rule comes from the step 6 tree |
| Money | Shane's formula: net EUR per 1,000 = 1,000 x coverage x (45 x uplift in target - 1.50), 95% interval from within-arm variance |
| Where to stop | train profit curve at 5%, 10%, ..., 100%, 1,000 bootstrap resamples. One-standard-error rule: the smallest share whose net is within one bootstrap SD of the best |
| From share to rule | the uplift score at that share, read on each seed's own scores and averaged |
| Lock | the rule and the list of 8 strategies written to targeting_rule.json before any evaluation outcome is loaded |
| Final check | 5,999 evaluation shoppers, Shane's formula. Paired bootstrap (1,000 resamples): how often A beats B, chance of net > 0, bad case = worst 5% |
| Added questions | model quality vs the naive model (codebook) · cannibalisation · budget view (margin per euro, last euro) · decisions under uncertainty · cost and margin scenarios |

### Model quality (the CMO's question 1)

| Model | Train: naive vs at 0.5 | Unseen: naive vs at 0.5 | AUC train / unseen |
|---|---|---|---|
| A · clicks (retargeted) | 89.3% vs 89.9% | 89.1% vs 90.3% | 0.777 / 0.770 |
| B · buys with ads (retargeted) | 85.8% vs 85.8% | 85.5% vs 85.4% | 0.721 / 0.723 |
| C · buys without ads (control) | 89.5% vs 89.5% | 89.6% vs 89.9% | 0.840 / 0.837 |

At 0.5 the models are barely more accurate than "nobody does it" (+1.2 points at most): the events are rare and the models seldom cross 0.5. They rank well, and the ranking holds on unseen shoppers. Lower cuts trade accuracy for coverage: at the base rate (0.107) the click model flags 28% of shoppers, catches 66% of the clickers, precision 25% (2.3 times random). Which cut is right is a euro question, answered below.

### Cannibalisation

* all 20,000 shoppers: 27% [20%, 33%] of the retargeted shoppers' orders were caused by the ads. Shane's file: 26.6%
* the fifth most likely to click: +0.8 pts [-2.9, +4.5], 3% of their orders caused, 74% card holders. 65% revisit organically without ads vs 40% with: the click replaces a visit that was coming anyway
* the other four fifths: 36% to 46% of orders caused
* margin per EUR 1 spent: 4.29 counting every order of a retargeted shopper (view-through), 1.98 counting orders after a click, 1.14 [0.85, 1.43] counting the orders the ads caused

### Choosing the rule on train

| Candidate (train, out-of-fold) | Retargeted | Net EUR per 1,000, 95% | Margin per EUR |
|---|---|---|---|
| retarget everyone | 100% | 149 [-370, 669] | 1.10 |
| no-card rule (Shane) | 74% | 814 [465, 1,164] | 1.73 |
| simple rule | 72% | 905 [525, 1,285] | 1.84 |
| uplift top 30% (the one-SE choice) | 30% | 934 [679, 1,190] | 3.08 |
| break-even rule (predicted uplift >= 3.33 pts) | 59% | 993 [659, 1,327] | 2.13 |

* the curve peaks at the top 55% (EUR 985), bootstrap SD EUR 168. Every share from 30% to 70% is within one SD, so the rule picks 30%
* the lock: retarget if predicted uplift >= 6.93 pts (6.91 / 6.95 on the two seeds). 29.4% of the evaluation shoppers sit above it
* the simple rule, as a sentence: retarget if the shopper never returned anything, or last visited 3+ days ago and isn't browsing luxury brands. One train shopper differs from the tree, whose first cut is a return rate of 3.5%, not 0
* noted before the final check: the break-even rule was the best candidate on train. The one-SE rule gave up EUR 59 of it on paper for half the spend, as planned

### The final check (5,999 unseen shoppers)

| Strategy | Retargeted | Spend per 1,000 | Net EUR per 1,000, 95% | Margin per EUR | Bad case |
|---|---|---|---|---|---|
| uplift ranking, no-card spend | 74% | 1,112 | 1,068 [510, 1,627] | 1.96 | 627 |
| break-even rule | 59% | 883 | 962 [452, 1,473] | 2.09 | 554 |
| no-card rule (Shane) | 74% | 1,112 | 835 [310, 1,359] | 1.75 | 389 |
| uplift rule (ours, locked) | 29% | 442 | 722 [334, 1,111] | 2.64 | 389 |
| simple rule | 73% | 1,094 | 654 [71, 1,236] | 1.60 | 171 |
| top clickers, no-card spend | 74% | 1,112 | 507 [-238, 1,251] | 1.46 | -130 |
| retarget everyone | 100% | 1,500 | 351 [-443, 1,144] | 1.23 | -308 |
| top clickers, same spend as ours | 29% | 442 | 24 [-565, 612] | 1.05 | -439 |

Bad case = 5th percentile of 1,000 bootstrap resamples. Shane's evaluator gives the same values for the no-card rule and retarget everyone (her interval differs by EUR 0.10, a slightly different variance estimator).

Paired comparisons, share of resamples where the first one earns more:

| Comparison | Difference EUR per 1,000, 95% | First better in |
|---|---|---|
| uplift vs top clickers, our spend | +678 [170, 1,212] | 99.7% |
| uplift vs top clickers, no-card spend | +558 [-12, 1,140] | 97.0% |
| uplift ranking vs no-card rule, same spend | +238 [-219, 665] | 85.8% |
| ours vs no-card rule | -121 [-580, 357] | 30.2% |
| ours vs retarget everyone | +345 [-296, 1,089] | 83.5% |
| break-even rule vs ours (post-hoc) | +244 [-80, 565] | 93.4% |
| break-even rule vs retarget everyone (post-hoc) | +589 [-8, 1,204] | 97.4% |
| break-even rule vs no-card rule (post-hoc) | +123 [-319, 571] | 71.1% |

### What it means

* the ranking holds: uplift beats clicks at every budget, and beats the card rule with the same budget in 86% of resamples
* the locked cut was too cautious. Positive in 100% of resamples and the best return per euro, but behind the no-card rule. Train had promised EUR 934, the unseen shoppers gave EUR 722: the 30% point's lead on train was partly noise. On unseen shoppers the curve is flat from 50% to 75% (EUR 994 to 1,046)
* recommendation: rank by uplift, retarget while the predicted uplift covers cost / margin (3.33 pts today, about 59% of shoppers). Chosen after the final check, so it is a lead for the pilot, not a confirmed result. It was also the best candidate on train
* no scoring system yet: use the no-card rule. The simple rule didn't hold up (EUR 905 on train, 654 on unseen shoppers)

### If the numbers change

Break-even rule (retarget if predicted uplift >= cost / margin) on unseen shoppers, the one-SE cut in brackets:

| Cost per shopper | Margin EUR 30 | Margin EUR 45 | Margin EUR 60 |
|---|---|---|---|
| EUR 1.00 | top 59% · 641 (513) | top 68% · 1,387 (921) | top 72% · 1,995 (1,511) |
| EUR 1.50 | top 44% · 428 (245) | top 59% · 962 (770) | top 66% · 1,640 (1,177) |
| EUR 2.00 | top 31% · 181 (147) | top 49% · 765 (620) | top 59% · 1,283 (1,027) |
| EUR 3.00 | top 16% · 31 (130) | top 31% · 271 (221) | top 44% · 856 (489) |

The break-even rule earns more in 11 of 12 cells and never loses money. The exception is the harshest cell, where only the top 16% qualify and the top of the ranking over-promises. Retarget everyone loses money in 6 of 12, as soon as the break-even passes the average effect on these shoppers (4.1 pts).

### Lessons

* pick the cut from euros, not from a statistical tie-break. The one-SE rule guards against overspending, but at 5% steps the train curve was too noisy to show where its flat top starts
* lock the comparisons before looking. The lock file is what makes it possible to say which result is confirmed (the locked rule, the ranking vs clicks) and which is a lead (the break-even rule)

### Reproducibility

No model is fitted in this notebook, and the bootstrap is seeded. Every table is identical with scikit-learn 1.5.2 / pandas 2.2.3 and 1.9.1 / pandas 3.0.5.
