N U M B E R S · S H E E T

# EVERY HEADLINE NUMBER. ONE PLACE.

Written by notebooks/06_targeting.ipynb from the saved tables. Copy numbers from here into the exec summary, the deck and the video script, never from memory.

Data: *all 20,000* = the whole experiment, no model involved · *train, out-of-fold* = 14,001 train shoppers, every score from models that never saw them · *evaluation* = the 5,999 shoppers no model has seen. Brackets = 95% intervals. Simulated teaching data.

| Topic | Number | What it means | Data | Source (outputs/tables unless noted) |
|---|---|---|---|---|
| Experiment | +3.80 pts [2.83, 4.77] | average effect of the ads on the 14-day buy rate (14.3% vs 10.5%) | all 20,000 (Shane) | experiment_validation/primary_itt_economics.csv |
| Experiment | 27% [20%, 33%] | share of the retargeted shoppers' orders that the ads caused (Shane's file: 26.6%) | all 20,000 | notebook 06, B1 |
| Reports | EUR 4.29 / EUR 1.98 / EUR 1.14 | margin per EUR 1 spent: counting every order / orders after a click / orders the ads caused | all 20,000 | targeting_reported_vs_real.csv |
| Clicks | 3% | share of orders caused by the ads among the fifth most likely to click (74% card holders) | train, out-of-fold | targeting_cannibalisation_by_click.csv |
| Models | 0.770 / 0.723 / 0.837 | AUC on unseen shoppers: clicks / buys with ads / buys without ads | evaluation | targeting_model_quality_evaluation.csv |
| Models | 89.9% vs 89.3% | click model accuracy at 0.5 vs the naive 'nobody clicks' model; it finds only 15% of the clickers | train, out-of-fold | targeting_model_quality_train.csv |
| Uplift | 0.96 | rank correlation, predicted vs observed uplift across 10 tenths | train, out-of-fold | uplift_by_tenth.csv |
| Uplift | +13.5 / -5.6 pts | observed uplift in the top / bottom tenth of predicted uplift | train, out-of-fold | uplift_by_tenth.csv |
| Uplift | 59% · +7.1 pts | persuadables: share of shoppers and observed uplift | train, out-of-fold | uplift_shopper_types.csv |
| Uplift | 21% · -1.7 pts | sleeping dogs: share of shoppers and observed uplift | train, out-of-fold | uplift_shopper_types.csv |
| Targeting | EUR 351 [-443, 1,144] | retarget everyone: net per 1,000 shoppers, 100% retargeted, spend EUR 1,500 | evaluation | targeting_strategies_evaluation.csv |
| Targeting | EUR 835 [310, 1,359] | no-card rule: net per 1,000 shoppers, 74% retargeted, spend EUR 1,112 | evaluation | targeting_strategies_evaluation.csv |
| Targeting | EUR 722 [334, 1,111] | locked uplift rule (top 30% on train): net per 1,000 shoppers, 29% retargeted, spend EUR 442 | evaluation | targeting_strategies_evaluation.csv |
| Targeting | EUR 962 [452, 1,473] | break-even rule (recommended, chosen after the evaluation): net per 1,000 shoppers, 59% retargeted, spend EUR 883 | evaluation | targeting_strategies_evaluation.csv |
| Targeting | EUR 1,068 [510, 1,627] | uplift ranking at the no-card spend: net per 1,000 shoppers, 74% retargeted, spend EUR 1,112 | evaluation | targeting_strategies_evaluation.csv |
| Targeting | EUR 24 [-565, 612] | top clickers at our spend: net per 1,000 shoppers, 29% retargeted, spend EUR 442 | evaluation | targeting_strategies_evaluation.csv |
| Targeting | +238 [-219, 665] · 85.8% | uplift ranking vs no-card rule, same spend: difference in EUR per 1,000, and the share of 1,000 resamples where the first one earns more | evaluation | targeting_equal_spend_evaluation.csv |
| Targeting | +558 [-12, 1,140] · 97.0% | uplift ranking vs top clickers, no-card spend: difference in EUR per 1,000, and the share of 1,000 resamples where the first one earns more | evaluation | targeting_equal_spend_evaluation.csv |
| Targeting | +678 [170, 1,212] · 99.7% | uplift ranking vs top clickers, our spend: difference in EUR per 1,000, and the share of 1,000 resamples where the first one earns more | evaluation | targeting_equal_spend_evaluation.csv |
