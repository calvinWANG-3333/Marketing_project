B R E U N I N G E R · R E T A R G E T I N G · E S S E C × C E N T R A L E S U P É L E C

# WHO SHOULD WE RETARGET?

RETARGETING REPORTS LOOK GREAT. MANY OF THOSE ORDERS WOULD HAVE COME ANYWAY.

This repo finds the shoppers the ads actually move, and prices every targeting rule in euros.

Marketing Analytics · MSc Data Science & Business Analytics · group project, December 2026.
The data are simulated for teaching. They are not real Breuninger data, results or practices.

![Variable roles](outputs/figures/eda_variable_roles.png)

## THE QUESTION

The CMO asks two things:

1. Can we predict who clicks a retargeting ad, and who buys within 14 days?
2. More important: for which shoppers do the ads create extra orders, and for which do they only cost money?

Then: a targeting rule that maximises profit, compared with retargeting everyone and with retargeting the shoppers most likely to click.

## THE DATA

* 20,000 shoppers who viewed a product or abandoned a cart without buying
* 70% randomly assigned to retargeting ads, 30% held back as a control group with no ads
* 26 columns: profile, behaviour before the test, the assignment, and three outcomes over 14 days
* every column documented in [docs/data_dictionary.md](docs/data_dictionary.md)

## THE ECONOMICS

| Item | Value |
|---|---|
| Cost of retargeting one shopper for 14 days | EUR 1.50 |
| Contribution margin of one order, after returns | EUR 45 |
| Break-even uplift | 1.50 / 45 = 3.33 percentage points |

An ad pays for itself only if it lifts a shopper's chance of buying by at least 3.33 points.

## THE RULES

* CLICKS ARE NOT CAUSALITY. The random control group is the only fair measure of what the ads cause.
* NOTHING FROM THE FUTURE. clicked and organic_revisit happen after the ad decision. Never features.
* ACCURACY IS NOT THE METRIC. About 1 shopper in 10 clicks or buys. A model that always says no scores 89%.

## PIPELINE

| Step | What | Notebook | Status |
|---|---|---|---|
| 1 | Repo, config, data dictionary, chart style, export center | src/ | done |
| 2 | Health checks, EDA for the group, EDA for the models | notebooks/01_eda.ipynb | done |
| 3 | Experiment checks, conversion lift, profitability and baseline policy comparison | [02 · Experiment readout](notebooks/02_experiment_readout.ipynb) | done |
| 4 | Feature engineering: frozen folds, one adoption rule, two feature sets | [03 · Features](notebooks/03_features.ipynb) | done |
| 5 | Click and conversion models: 5 families x 3 tasks, tuned, scores for Shane | [04 · Models](notebooks/04_models.ipynb) | done |
| 6 | Uplift: four learners compared, ranking checked against the arms, four shopper types | [05 · Uplift](notebooks/05_uplift.ipynb) | done |
| 7 | Targeting rule: profit curve, a rule locked before the final check, every strategy priced on unseen shoppers, cost and margin scenarios | [06 · Targeting](notebooks/06_targeting.ipynb) | done |

## WHAT THE EDA FOUND

* 65 data checks, 0 failures. One clean file, data/processed/breuninger_clean.csv, feeds every later step.
* Retargeted shoppers ordered at 14.3%, control at 10.5%. But fewer retargeted shoppers came back on their own: 26.8% vs 33.1%. Some clicks look like visits that were coming anyway.
* The most likely clickers are also the most likely to buy without any ad. Card holders click 22.4% of the time (others 6.8%) and buy anyway 26.3% of the time (others 4.9%).
* organic_revisit alone ranks buyers with an AUC of 0.874, far above any honest feature. Nobody buys without coming back: it's half the answer, so it's leakage.
* pages_viewed and time_on_site_min are near copies (r = 0.97). customer_type is fully decided by past_orders_12m.

![Where everyone went](outputs/figures/eda_purchase_paths.png)

## WHAT FEATURE ENGINEERING FOUND

* Every feature set is judged on one thing: how well B - C ranks shoppers by uplift (AUUC gain, out-of-fold, train split only). Shane's 5,999 evaluation shoppers stay untouched.
* Logistic regression: 10.99 -> 12.44 extra orders per 1,000 shoppers above random targeting. Two fixes did it: log of cart value and no near-copy of pages viewed (+0.45), then category out (+1.00, confirmed on fresh folds).
* XGBoost: only the two exact copies go. Same score, simpler input. It still trails the logistic regression, and the gap sits in the control-arm model. That's step 5.
* Six new features tested, none passed. Momentum helps predict clicks and hurts the uplift ranking: who clicks is not who the ad moves.
* Every decision, with its numbers, in the [modelling journal](docs/modelling_journal.md).

![The area is the score](outputs/figures/fe_uplift_curves.png)

## WHAT THE MODELS FOUND

* Clicks are predictable: AUC 0.775. The top 10% of shoppers by predicted click hold 38% of all clickers.
* Buying without any ad is the easiest thing to predict (AUC 0.840), buying with ads the hardest (0.720).
* 9 of the 10 strongest click drivers push "buys without any ad" the same way: card holders, email traffic, frequent buyers, open carts. The model that finds clickers mostly finds people who'd buy anyway.
* Each arm gets the model its data can carry: XGBoost for buys with ads (9,759 shoppers), a logistic regression for buys without (4,242). Together they rank uplift best: 14.2 extra orders per 1,000 above random targeting, out-of-fold on the train split.
* Shane's score file for the 5,999 evaluation shoppers: [outputs/models/evaluation_scores.csv](outputs/models/evaluation_scores.csv). Scored once, no evaluation outcome looked at.

![Same people. Both sides.](outputs/figures/models_drivers.png)

## WHO THE ADS ACTUALLY MOVE

* The T-learner from step 5 beats three other uplift methods (S-learner, X-learner, transformed outcome) on the train split.
* Its ranking holds against the arms: sorted into ten groups by predicted uplift, the observed uplift falls from +13.5 points (top tenth) to -5.6 (bottom tenth). Rank correlation 0.96.
* 59% of shoppers are persuadables: +7.1 points, EUR 1.69 net per retargeted shopper. Mostly new customers with an open cart.
* The bottom tenth buys less when retargeted (-5.6 points, 95% interval -10.9 to -0.3): sleeping dogs. Loyal card holders who visited in the last couple of days.
* Pay for new customers with a cart. Stop paying for loyal card holders who visited this week.

![Four kinds of shopper](outputs/figures/uplift_shopper_types.png)

## THE TARGETING RULE

* Out of every 100 orders from retargeted shoppers, 27 were caused by the ads. The other 73 would have happened anyway.
* The report says EUR 4.29 of margin per euro spent. The ads really bring back EUR 1.14.
* Ranking by uplift beats ranking by clicks at every budget. Same spend, 5,999 unseen shoppers: +EUR 678 per 1,000, ahead in 99.7% of resamples.
* The rule locked before the final check (top 30% by predicted uplift) earned EUR 722 per 1,000 on unseen shoppers: positive and the best return per euro, but too cautious.
* Recommended: rank by uplift, retarget while the predicted uplift covers cost / margin (3.33 points today, 59% of shoppers). EUR 962 per 1,000 vs EUR 351 for retargeting everyone and EUR 835 for the no-card rule. Chosen after the final check, so it goes to a pilot first.
* Every headline number, with its source: [docs/numbers_sheet.md](docs/numbers_sheet.md).

![The ranking wins](outputs/figures/targeting_strategies.png)

## REPO MAP

```
data/
  raw/                breuninger_retargeting.csv, codebook_breuninger.pdf
  processed/          breuninger_clean.csv (written by 01_eda), folds.csv (frozen CV folds, written by 03_features)
src/
  config.py           paths, economics, column roles, feature lists
  data_dictionary.py  every column: meaning, role, allowed values, ML use
  helpers.py          loading, health checks, rate tables, Excel writer
  plots.py            chart style and chart functions
  exports.py          everything the export center can produce
  features.py         feature groups, derived features, the two final feature sets
  evaluation.py       split, folds, out-of-fold A / B / C, AUUC gain, policy value
  models.py           the five model families, search spaces, tuning
  uplift.py           S-learner, X-learner, transformed outcome, bootstrap, observed uplift with intervals
  targeting.py        thresholds, cannibalisation, profit curve, where to stop, strategy values, the sensitivity workbook
notebooks/
  01_eda.ipynb        step 2
  02_experiment_readout.ipynb  step 3 (Shane)
  03_features.ipynb   step 4
  04_models.ipynb     step 5
  05_uplift.ipynb     step 6
  06_targeting.ipynb  step 7
  export_center.ipynb tables and charts for the dashboard and the deck
analysis/
  experiment_validation/  R scripts behind step 3 and the policy evaluator (Shane)
outputs/
  figures/            every chart, png
  tables/             every table, csv + Excel (targeting_sensitivity.xlsx: live cost and margin formulas)
  export/             whatever the export center last produced
  models/             tuned settings, out-of-fold predictions and uplift, evaluation_scores.csv (for Shane), targeting_rule.json (the locked rule)
docs/
  data_dictionary.md
  modelling_journal.md  every modelling decision with its evidence
  numbers_sheet.md    every headline number, what it means, where it comes from
  experiment_validation*.md  step 3 handoff, report and slide notes (Shane)
assets/fonts/         Archivo and JetBrains Mono (SIL Open Font License)
```

## RUN IT

```
pip install -r requirements.txt
jupyter lab
```

Open the notebooks in order and Run All. 01_eda.ipynb takes under a minute. 03_features.ipynb reads its saved results by default (under a minute); set RUN_EXPERIMENTS = True to re-run every fit (5 to 10 minutes).

04_models.ipynb and 05_uplift.ipynb also read their saved results by default (about a minute each); RUN_EXPERIMENTS = True fits everything again (30 to 40 and 10 to 15 minutes). 06_targeting.ipynb fits nothing and runs in under a minute.

On a Mac, if `import xgboost` complains about libomp: `brew install libomp`.

## FOR THE DASHBOARD

1. Run notebooks/01_eda.ipynb once.
2. Open notebooks/export_center.ipynb and edit the settings cell: which segments, which tables, which charts.
3. Run All. Everything lands in outputs/export/:
   * dashboard_export.xlsx: one sheet per table, rate columns are live formulas (=G2/D2), so every number can be traced
   * one csv per table: the easiest input for Power BI, Tableau or Looker Studio
   * one png per chart

No Python at hand? The default export is already committed in outputs/export/.

The targeting numbers with live formulas: outputs/tables/targeting_sensitivity.xlsx. Change the cost (B2) or the margin (B3) on the inputs sheet and every euro on the curve and strategy sheets follows.

The model scores for the policy evaluator are in outputs/models/evaluation_scores.csv:

```
Rscript analysis/experiment_validation/evaluate_policies.R data/processed/breuninger_clean.csv outputs/experiment_validation/with_model_scores outputs/models/evaluation_scores.csv outputs/experiment_validation/policy_evaluation_split.csv
```

For causal lift, policy economics and confidence intervals, use the separate [experiment and validation outputs](outputs/experiment_validation/). The [experiment handoff](docs/experiment_validation.md) explains the metrics, model scores and reproducible commands.

## WORKSTREAMS

* Modelling and data pipeline · Calvin Wang
* Experiment and validation · Shane Tao
* Market and business analysis
* Dashboard and visualisation
* Storytelling and deliverables
