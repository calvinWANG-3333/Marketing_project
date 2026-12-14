# Topic 3 · Experiment & Validation

## Status after Ruihang's repo update · 14 December

Ruihang's [EDA, Part A](https://github.com/calvinWANG-3333/Marketing_project/blob/main/notebooks/01_eda.ipynb) and [data dictionary](https://github.com/calvinWANG-3333/Marketing_project/blob/main/docs/data_dictionary.md) are the shared references for the dataset and descriptive results. The repo's next step is `notebooks/02_experiment_readout.ipynb`. This workstream supplies the experiment checks, causal readout, uncertainty, profitability test and strategy comparison for that step.

The repo's clean data preserve all 20,000 shopper IDs and the same experiment observations. The main arm-level conversion rates agree with Ruihang's export. All figures below are from the simulated teaching case.

## Slide 1 — Retargeting lifted conversion by 3.80 percentage points

- **20,000 simulated shoppers** in a randomized ad vs. no-ad experiment. Outcome measured over 14 days.
- **14.30% vs. 10.50% conversion.** Incremental lift was **+3.80 pp** (95% CI +2.83 to +4.77 pp).
- **3.33 pp to break even**, based on €1.50 per targeted shopper and €45 contribution margin per order.
- **+€0.21 net per targeted shopper** (95% CI −€0.23 to +€0.64). The full-audience estimate leaves profitability uncertain.

Speaker note: Adjusting for baseline shopper and visit characteristics gives +3.82 pp. The one-sided test above the profitability threshold yields p = 0.172 for the primary estimate.

## Slide 2 — Shoppers without a loyalty card are the first audience to test

| Targeting rule | Audience reached | Incremental orders per 1,000 | Net contribution per 1,000 (95% CI) |
|---|---:|---:|---:|
| Retarget everyone | 100% | 41.1 | €351 (−€443 to +€1,145) |
| No Breuninger Card | 74.2% | 43.3 | €835 (+€310 to +€1,359) |
| Top predicted click scores | 74.2% | 31.8 | €319 (−€436 to +€1,075) |

- At equal spend, the no-card rule led the click baseline by **€515 per 1,000 eligible shoppers** (95% CI −€128 to +€1,158).
- The result supports testing the no-card rule first. The comparison remains uncertain.

Speaker note: All strategies use the same 5,999 evaluation shoppers. The click baseline is a logistic regression trained on a separate set of assigned ad recipients, with an evaluation AUC of 0.732 among ad recipients. The no-card rule was identified using the original dataset, so its evaluation on this subset is an internal comparison. Values are incremental relative to no retargeting. The full-sample figures on Slide 1 and the split-sample figures here use different denominators.

## Slide 3 — Validate profitability before increasing spend

- Run a **50/50 randomized ad vs. no-ad pilot** among shoppers without a Breuninger Card.
- Plan for about **6,070 eligible shoppers** if control conversion is about 4.9% and the pilot is designed to detect +5.0 pp against the +3.33 pp profitability hurdle.
- **Scale** if the one-sided 95% lower confidence limit exceeds the hurdle. **Continue testing** if the interval straddles it. **Pause and review** if even the one-sided upper limit falls below the hurdle.

Speaker note: Set the sample size, spend cap and 14-day outcome window before launch. The 6,070 estimate assumes 80% power, a one-sided 5% significance level and the stated rates. Planning for true uplifts of 4.5 or 6.0 pp gives approximately 12,020 or 2,510 shoppers. Monitor assigned counts, ad delivery, actual spend and complete conversion tracking. Allow the final enrollee's 14-day window to end before reading the results.

## Dashboard handoff · Huijie

- Use the team's `outputs/figures/`, `outputs/tables/` and `notebooks/export_center.ipynb` for descriptive charts and audience breakdowns.
- Use `outputs/experiment_validation/baseline_policy_values.csv` for the strategy comparison and `baseline_policy_comparisons.csv` for the paired intervals. Use `primary_itt_economics.csv` for the full-experiment headline.
- Suggested dashboard controls are eligible audience size, cost per target and contribution margin per order. Use the observed targeting share and uplift for each strategy.
- For an eligible pool of size `N`, calculate `targets = N × target share`, `incremental orders = targets × uplift` and `net contribution = incremental orders × margin − targets × cost`. The no-retargeting row has zero orders, spend and net contribution by definition. Label changes in cost, margin or pool size as scenarios.
- Use `targeting_policy_value_exploratory.csv` for optional audience exploration. Label it as the full-sample exploration and keep its metrics separate from the comparison sample.

## Business handoff · Hélène

- The case supports incremental conversion lift and a pilot for shoppers without a Breuninger Card. Full-audience profitability remains uncertain under the case economics.
- The cost ceiling at the observed overall lift is about €1.71 per target. At the lower end of the overall two-sided 95% lift interval, the ceiling is about €1.27.
- New shoppers are a subset of the no-card audience in this case. The randomized comparison estimates that about 27% of treated orders were incremental in aggregate. The organic revisit indicator fell by 6.34 pp and is a separate outcome.

## Modelling handoff · Ruihang

- Agree on one split before fitting or tuning. The proposed `outputs/experiment_validation/policy_evaluation_split.csv` keeps 5,999 evaluation shoppers. If the modelling pipeline has already fixed another split, reconcile the manifests before comparing policy values.
- Score every evaluation shopper in both assignment groups. Export `customer_id` and `p_click` for click ranking. For uplift ranking, export both `p_convert_treated` and `p_convert_control`. The two conversion columns represent the same shopper scored under the two assignment scenarios.
- Fit any click model on the assigned ad group. Its score represents the predicted probability of a click if the shopper is targeted. The evaluator assigns the same number of targets as the no-card rule, then measures actual conversion lift and contribution using the randomized arms.
