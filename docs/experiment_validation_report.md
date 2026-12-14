# Breuninger Retargeting: Experiment & Validation

## Decision question

Does retargeting create incremental contribution profit, and which observable customer groups should Breuninger test for future targeting?

The primary estimand is the intent-to-treat (ITT) difference in 14-day conversion between shoppers randomly assigned to retargeting and control. The decision metric is incremental net contribution per targeted shopper.

## Data and assumptions

- 20,000 simulated shopper records, one row per shopper, with 26 fields and no missing values.
- 13,941 shoppers assigned to retargeting and 6,059 to control. Customer IDs are unique.
- The codebook describes approximately 70/30 random assignment and a 14-day outcome window.
- Campaign economics supplied in the codebook: €1.50 per targeted shopper and €45 contribution margin per order after returns.
- Break-even incremental conversion uplift: €1.50 / €45 = **3.33 percentage points**.
- Treatment assignment is the basis for causal inference. All assigned shoppers stay in their assigned group for the primary ITT analysis.

The source codebook states that the dataset is simulated for teaching. Findings do not describe actual Breuninger customers, campaigns or performance.

## Overall experiment result

| Measure | Estimate |
|---|---:|
| Control conversion | 10.50% |
| Retargeted conversion | 14.30% |
| ITT uplift | **+3.80 pp** |
| 95% confidence interval | +2.83 to +4.77 pp |
| Net contribution per targeted shopper | **€0.21** |
| 95% confidence interval for net contribution | −€0.23 to +€0.64 |
| Net ROI point estimate | 14% |
| One-sided p-value for uplift above 3.33 pp | 0.172 |

The experiment provides strong evidence that retargeting increases conversion above zero. It does **not** establish that the overall campaign clears the 3.33 pp profitability threshold. The point estimate is just 0.47 pp above break-even, and the net contribution interval includes a loss.

## Audience evidence

Treatment effects differ across several pre-treatment customer characteristics. HC2 robust omnibus interaction tests, with Holm correction across 12 segment families, found heterogeneity for customer type, Breuninger Card status, traffic source, brand tier, sale-item views and app-user status. Other tested families did not show adjusted evidence of different treatment effects.

The following segment estimates are unadjusted within-segment risk differences and confidence intervals. They are useful for choosing a prospective test, but are not independent validation because the same dataset was used to discover them.

| Pre-treatment audience | Uplift (95% CI) | Net contribution / targeted shopper (95% CI) |
|---|---:|---:|
| New shoppers | +7.20 pp (6.30, 8.10) | €1.74 (€1.34, €2.15) |
| No Breuninger Card | +5.79 pp (4.92, 6.66) | €1.10 (€0.71, €1.50) |
| Social traffic | +8.62 pp (6.85, 10.40) | €2.38 (€1.58, €3.18) |
| App non-users | +4.71 pp (3.73, 5.70) | €0.62 (€0.18, €1.06) |
| Sale items viewed | +5.92 pp (4.39, 7.45) | €1.16 (€0.48, €1.85) |
| Returning shoppers | +1.33 pp (−0.16, 2.83) | −€0.90 (−€1.57, −€0.23) |
| Breuninger Card holders | −1.61 pp (−4.20, 0.99) | −€2.22 (−€3.39, −€1.06) |

New shoppers are all in the no-card group in this dataset. Those rules are nested, so their audiences must not be added together. The simple policy comparison estimates net contribution per 1,000 shoppers in the full pool at about €210 for retarget-all, €735 for new shoppers, €820 for no-card shoppers and €430 for Social traffic. These are exploratory policy values from the same sample, not proven future returns. Social has the highest estimated return per targeted shopper but the smallest reach among these three candidate groups. The no-card rule has the highest estimated total net contribution among the simple rules tested.

## Validation and technical approach

1. **Primary effect:** unadjusted ITT risk difference with HC2 robust standard error and 95% confidence interval. Test against both zero and the 3.33 pp break-even threshold.
2. **Assignment check:** compare all pre-treatment characteristics using standardized mean differences. The maximum absolute SMD is 0.029, consistent with good observed balance.
3. **Treatment heterogeneity:** fit treatment-by-segment interactions for 12 actionable pre-treatment variables. Use HC2 robust omnibus Wald tests and Holm correction across the families. Report subgroup-level estimates as exploratory, with their uncertainty.
4. **Economic translation:** convert uplift and confidence limits using `€45 × uplift − €1.50`. The implied cost ceiling at the point estimate is €1.71 per shopper; using the two-sided 95% lower confidence limit it is €1.27. At the supplied €1.50 cost, the point estimate needs €39.48 margin per order to break even; the 95% lower limit would require €52.95.
5. **Channel-substitution diagnostic:** organic revisit is 6.34 pp lower in the retargeting group (95% CI −7.73 to −4.94 pp). This is consistent with channel substitution, but it does not identify how many purchases were cannibalised. Conversion is the causal business outcome here.
6. **Robustness:** adjusting for centered baseline features and interacting them with assignment yields +3.82 pp (95% CI +2.92 to +4.72 pp). The adjusted one-sided p-value against break-even is 0.144.

## Internal policy comparison

We set aside 5,999 shoppers from the randomized case for a common policy evaluation. We fitted a logistic click model using only ad-assigned training shoppers and pre-assignment features. On the evaluation set, click AUC was 0.732 among ad-assigned shoppers. We scored both arms and ranked the highest click scores at the same coverage as the no-card rule.

| Policy | Coverage | Incremental orders per 1,000 | Net contribution per 1,000 (95% CI) |
|---|---:|---:|---:|
| Retarget everyone | 100% | 41.1 | €351 (−€443 to +€1,145) |
| No Breuninger Card | 74.2% | 43.3 | €835 (+€310 to +€1,359) |
| Top baseline click scores | 74.2% | 31.8 | €319 (−€436 to +€1,075) |

For each fixed rule, we multiply the randomized conversion-rate difference within its target audience by audience coverage. We multiply incremental conversions by €45 and subtract the cost of targeting, at €1.50 per targeted shopper. Intervals use the within-arm variance of the conversion-rate estimators, conditional on observed coverage. The paired interval accounts for overlap between policy audiences. At equal spend, the no-card rule leads the click baseline by **€515 per 1,000** (95% CI −€128 to +€1,158). The split is independent of baseline model fitting. The team had already identified the no-card rule in the full dataset, so its result is an internal comparison. The team can add its own scores using the same split and policy metrics.

## Prospective test recommendation

Use **no-card shoppers as the primary candidate policy** for a confirmatory randomized test, with new shoppers as a pre-specified nested subgroup. Keep a control holdout among no-card shoppers and report the new-shopper and returning-no-card effects separately. Evaluate Social as a secondary candidate if the team has a specific channel execution plan. Do not combine these overlapping audiences or claim the highest in-sample segment is optimal without a held-out evaluation.

Set the prospective success rule at a one-sided 95% lower confidence limit above 3.33 pp, given the supplied cost and margin. Use a 50/50 split for the no-card pilot. With 4.93% control conversion, a true uplift of 5.0 pp and one-sided 5% significance, the normal approximation gives about 6,070 no-card shoppers for 80% power. The planning range is 2,510 to 12,020 shoppers for true lifts of 6.0 and 4.5 pp, respectively. Update the design with the anticipated eligible volume, realised costs and a decision-relevant effect before launch. The educational case supports the pilot design. A live test would supply evidence on actual campaign performance.

## Recommendation

Do not recommend broad scale-up from the overall average alone. The simulated experiment supports a positive average conversion effect but does not establish overall profitability. Treat new shoppers and no-card shoppers as promising targeting hypotheses, then validate the selected policy prospectively with a randomized holdout and a profit-threshold decision rule. Keep click prediction as an operational targeting input, not as evidence that the ad caused additional orders.

## Scope boundary

This workstream covers the causal experiment, business economics, treatment heterogeneity, a reference click model, policy comparison and pilot design. The modelling team's scores can be added to the same evaluation. The dashboard team can use the exported policy tables and formulas in the team handoff.
