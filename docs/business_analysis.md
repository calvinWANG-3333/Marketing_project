# Breuninger market and business analysis

Hélène, Topic 3  
Simulated teaching case, 17 December 2026

## Who should Breuninger retarget?

**We recommend a limited, randomised pilot.** Test a rule that targets shoppers when an ad is predicted to increase their 14-day purchase probability by more than 3.33 percentage points (pp). Use shoppers without a Breuninger Card as the benchmark audience. Hold off on a full rollout.

In the [team’s simulated experiment](https://github.com/Anti-Shane/Marketing_project/blob/shane/experiment-validation/docs/experiment_validation_report.md), about 105 of every 1,000 shoppers ordered without retargeting, compared with 143 with retargeting. That puts the campaign’s contribution at **38 extra orders per 1,000**. We cannot tell which individual shoppers would have ordered anyway.

### Why loyalty matters in premium fashion

Online sales accounted for **44.2% of German fashion and accessories sales in 2025**, according to the [HDE Online-Monitor 2026, p. 12](https://einzelhandel.de/images/presse/Pressekonferenz/2026/onlinemonitor26/Online_Monitor_2026.pdf#page=12). [Breuninger](https://digital.breuninger.com/digital-business_customer-success) serves premium and luxury shoppers across its stores, website and app. [Zalando Plus](https://corporate.zalando.com/en/technology/zalando-evolves-its-plus-programme-reward-customers-loyalty) rewards purchases and newsletter sign-ups. Both retailers give customers reasons to return through their own channels.

Members of [Beyond by Breuninger](https://www.breuninger.com/de/beyond) earn points in stores, online and in the app, even without the payment card. A shopper without a card can already be loyal. Keep normal loyalty communications consistent across test groups so the experiment isolates the value of paid ads.

### What the customer segments tell us

| Audience | 14-day lift | How to use the finding |
| --- | ---: | --- |
| New shoppers | +7.20 pp | Track first orders separately. Every new shopper in this sample also belongs to the no-card group. |
| No card | +5.79 pp | Use this group as a simple benchmark. Separate new and returning shoppers when reporting results. |
| Social referrals | +8.62 pp | Check results by traffic source. Social has the highest lift here but a smaller audience than no-card. |
| Returning shoppers | +1.33 pp | Avoid automatic retargeting based on purchase history. The average lift falls below break-even. |
| Cardholders | −1.61 pp | Keep loyalty benefits in place. The estimate is too uncertain to conclude that ads reduce orders. |

*Shane Tao, Experiment & Validation, “Audience evidence”. These overlapping groups come from 20,000 simulated shoppers. The estimates are exploratory. They do not measure actual Breuninger performance.*

## How much reach is worth paying for?

**Treat the budget as a ceiling.** Each additional order contributes €45 after returns. Each shopper targeted costs €1.50. Dividing cost by margin gives a break-even lift of 3.33 pp. For example, an ad that raises purchase probability from 30% to 32% would lose €0.60 per shopper. A rise from 6% to 11% would add €0.75. These examples illustrate why ranking by purchase probability can waste budget.

### Expected results per 1,000 eligible shoppers

| Targeting rule | Reach | Ad spend | Extra orders | Net contribution (95% CI) |
| --- | ---: | ---: | ---: | ---: |
| Lift above 3.33 pp | 58.9% | €884 | ≈41.0 | €962 (€452 to €1,473) |
| Highest uplift scores | 74.2% | €1,112 | 48.5 | €1,068 (€510 to €1,627) |
| No card | 74.2% | €1,112 | 43.3 | €835 (€310 to €1,359) |
| Highest click scores | 74.2% | €1,112 | 36.0 | €507 (−€238 to €1,251) |
| Everyone | 100% | €1,500 | 41.1 | €351 (−€443 to €1,145) |

*Experiment & Validation, “Policy comparison” and “Prospective test”, 5,999 evaluation shoppers. Net contribution equals €45 per extra order less ad spend. CI means confidence interval. The threshold order estimate uses rounded figures. We calculated changes in spend before rounding.*

**Why start at 58.9% reach?** Ranking shoppers by predicted uplift and selecting the top 74.2% gives the highest estimated contribution. The threshold retains around **90% of that contribution with 21% less ad spend**. Expanding to 74.2% would cost about €229 more for an estimated €106 in additional net contribution.

**Is the model better?** At equal spend, the broader uplift rule leads no-card by €234 per 1,000 (paired 95% CI −€221 to +€689). Its lead over click targeting is €562 (−€24 to +€1,147). Both intervals include zero, so neither result establishes that the model wins.

### How much can the model cost to run?

At their respective spending levels, the threshold and no-card rules differ by **€127 per 1,000 eligible shoppers** (€962 less €835). If scoring and maintenance cost an extra €150, the model would return €812. The simpler rule would lead by €23. Finance should price this work before committing to the model.

*The €150 cost is illustrative. There is no paired interval for the €127 gap. The team chose the threshold after reviewing the evaluation sample and identified the no-card rule using the full dataset.*

## When should Breuninger expand?

**Check prices before each campaign.** The average lift of 3.80 pp across 20,000 shoppers implies €210 per 1,000. The 95% interval for lift (2.83 to 4.77 pp) crosses break-even. Raising the cost from €1.50 to €1.80 alone turns that €210 into a €90 loss.

### Sensitivity to cost and margin

| Scenario | Cost per target | Margin per order | Break-even lift | No card | Threshold |
| --- | ---: | ---: | ---: | ---: | ---: |
| Case assumptions | €1.50 | €45 | 3.33 pp | €835 | €962 |
| Higher media cost | €1.80 | €45 | 4.00 pp | €613 | €785 |
| Lower margin | €1.50 | €35 | 4.29 pp | €402 | €552 |
| Both changes | €1.80 | €35 | 5.14 pp | €180 | €375 |

*Net contribution per 1,000 eligible shoppers before model costs, using rounded estimates for the 5,999 evaluation shoppers. Scenarios hold reach and orders fixed. Only the first row uses the case assumptions.*

With both changes, the original threshold audience yields an estimated €375, but its lower 95% confidence limit falls to **−€21**. At these prices, apply the **5.14 pp** cutoff to the scores and recalculate reach and contribution before committing spend.

### Proposed rollout plan

**Budget example.** The team’s stand-alone no-card test assumes 5 pp lift and 6,070 shoppers. A 50/50 split would cost **€4,552.50** in ads for 3,035 people. The comparison of both rules needs its own sample size and budget.

| Owner and timing | Action |
| --- | --- |
| Finance and CRM, before launch | Confirm margin after returns, agree a spending cap and estimate model costs. Keep routine loyalty contacts the same across groups. |
| Analytics, before launch | Size the test, freeze both rules and score a fresh cohort. Exclude clicks and organic revisits observed after assignment. |
| Media team, at launch | Split shoppers selected by one or both rules into three groups by eligibility. Randomly assign half of each to ads and half to control. |
| Analytics, after 14 days | Compare conversion by original assignment. Report reach, spend, extra orders and net contribution per 1,000 eligible shoppers under each rule. |

**Expand only if** the one-sided 95% lower bound for lift exceeds break-even. Adopt the model if its advantage reliably covers the extra cost. Otherwise, use no-card if it clears break-even. If the evidence is inconclusive, pause expansion.
