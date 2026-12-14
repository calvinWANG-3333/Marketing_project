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
| 4 | Feature engineering, fixed train/test split | notebooks/03_features.ipynb | |
| 5 | Click and conversion models | notebooks/04_models.ipynb | |
| 6 | Uplift model | notebooks/05_uplift.ipynb | |
| 7 | Targeting rule, profit by strategy, hand-off | notebooks/06_targeting.ipynb | |

## WHAT THE EDA FOUND

* 65 data checks, 0 failures. One clean file, data/processed/breuninger_clean.csv, feeds every later step.
* Retargeted shoppers ordered at 14.3%, control at 10.5%. But fewer retargeted shoppers came back on their own: 26.8% vs 33.1%. Some clicks look like visits that were coming anyway.
* The most likely clickers are also the most likely to buy without any ad. Card holders click 22.4% of the time (others 6.8%) and buy anyway 26.3% of the time (others 4.9%).
* organic_revisit alone ranks buyers with an AUC of 0.874, far above any honest feature. Nobody buys without coming back: it's half the answer, so it's leakage.
* pages_viewed and time_on_site_min are near copies (r = 0.97). customer_type is fully decided by past_orders_12m.

![Where everyone went](outputs/figures/eda_purchase_paths.png)

## REPO MAP

```
data/
  raw/                breuninger_retargeting.csv, codebook_breuninger.pdf
  processed/          breuninger_clean.csv (written by 01_eda)
src/
  config.py           paths, economics, column roles, feature lists
  data_dictionary.py  every column: meaning, role, allowed values, ML use
  helpers.py          loading, health checks, rate tables, Excel writer
  plots.py            chart style and chart functions
  exports.py          everything the export center can produce
notebooks/
  01_eda.ipynb        step 2
  export_center.ipynb tables and charts for the dashboard and the deck
outputs/
  figures/            every chart, png
  tables/             every table, csv + one Excel file
  export/             whatever the export center last produced
docs/
  data_dictionary.md
assets/fonts/         Archivo and JetBrains Mono (SIL Open Font License)
```

## RUN IT

```
pip install -r requirements.txt
jupyter lab
```

Open the notebooks in order and Run All. 01_eda.ipynb takes under a minute.

## FOR THE DASHBOARD

1. Run notebooks/01_eda.ipynb once.
2. Open notebooks/export_center.ipynb and edit the settings cell: which segments, which tables, which charts.
3. Run All. Everything lands in outputs/export/:
   * dashboard_export.xlsx: one sheet per table, rate columns are live formulas (=G2/D2), so every number can be traced
   * one csv per table: the easiest input for Power BI, Tableau or Looker Studio
   * one png per chart

No Python at hand? The default export is already committed in outputs/export/.

For causal lift, policy economics and confidence intervals, use the separate [experiment and validation outputs](outputs/experiment_validation/). The [experiment handoff](docs/experiment_validation.md) explains the metrics, model scores and reproducible commands.

## WORKSTREAMS

* Modelling and data pipeline · Calvin Wang
* Experiment and validation · Shane Tao
* Market and business analysis
* Dashboard and visualisation
* Storytelling and deliverables
