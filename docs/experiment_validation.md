# Experiment and validation

The experiment readout follows the shared EDA. Use the clean CSV produced by [01 · EDA](../notebooks/01_eda.ipynb).

- Read [02 · Experiment readout](../notebooks/02_experiment_readout.ipynb) for the overall effect, commercial threshold, audience evidence and pilot design.
- Use the [three slides](experiment_validation_slides.md) in the group deck and the [full report](experiment_validation_report.md) for methods and interpretation.
- Find the two R scripts in `analysis/experiment_validation/`. Both take an input CSV path and an output directory. The experiment script requires the R package `sandwich`. The policy evaluator uses base R.
- Use [the policy values](../outputs/experiment_validation/baseline_policy_values.csv) and [the paired policy comparisons](../outputs/experiment_validation/baseline_policy_comparisons.csv) for the dashboard. Use [the full experiment table](../outputs/experiment_validation/primary_itt_economics.csv) for the headline results. The policy comparison uses 5,999 evaluation shoppers. The headline uses all 20,000 shoppers.
- Coordinate with Ruihang on the split before fitting models. Export `customer_id` and `p_click` for all evaluation shoppers in both arms. If both arm-specific conversion probabilities are available, use `p_convert_treated` and `p_convert_control`. Pass the score CSV as the evaluator's third argument. If modelling uses a different split, pass the agreed manifest as the fourth argument. It must contain each `customer_id` and its `split` value (`train` or `evaluation`). The evaluator then refits the click baseline and compares all strategies on that split.

Run from the repo root:

```bash
Rscript analysis/experiment_validation/analyze_topic3.R data/processed/breuninger_clean.csv outputs/experiment_validation
Rscript analysis/experiment_validation/evaluate_policies.R data/processed/breuninger_clean.csv outputs/experiment_validation
```
