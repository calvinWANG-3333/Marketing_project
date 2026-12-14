#!/usr/bin/env Rscript

# Reproducible causal and business validation for Topic 3.
# This script uses the randomized assignment as the source of causal identification.
# Predictive modeling of clicks/conversion is outside this workstream.

args <- commandArgs(trailingOnly = TRUE)
input_file <- if (length(args) >= 1) args[[1]] else "/Users/txy/Desktop/DSBA/Market Analytics/Term Project/3/breuninger_retargeting.csv"
output_dir <- if (length(args) >= 2) args[[2]] else file.path(getwd(), "topic3_experiment_validation", "results")
dir.create(output_dir, recursive = TRUE, showWarnings = FALSE)

required_packages <- c("sandwich")
missing_packages <- required_packages[!vapply(required_packages, requireNamespace, logical(1), quietly = TRUE)]
if (length(missing_packages)) stop("Missing required R package(s): ", paste(missing_packages, collapse = ", "))

d <- read.csv(input_file, stringsAsFactors = FALSE, check.names = FALSE)
required <- c("customer_id", "retargeted", "converted", "clicked", "organic_revisit")
if (!all(required %in% names(d))) stop("The source file is missing required columns.")

# Accept the original Yes/No fields and the team's 1/0 clean CSV.
binary_fields <- c("breuninger_card", "newsletter", "app_user", "sale_items_viewed",
                   "cart_abandoned", "near_store", "retargeted", "clicked",
                   "organic_revisit", "converted")
for (column in intersect(binary_fields, names(d))) {
  d[[column]] <- as.character(d[[column]])
  d[[column]][d[[column]] %in% "0"] <- "No"
  d[[column]][d[[column]] %in% "1"] <- "Yes"
  if (!all(d[[column]] %in% c("Yes", "No"))) {
    stop("Expected Yes/No or 1/0 coding for ", column, ".")
  }
}

# Protocol: all assigned shoppers remain in the ITT denominator; outcomes are 14-day indicators.
if (anyDuplicated(d$customer_id)) stop("customer_id is not unique.")
if (anyNA(d)) stop("Missing values found. Resolve and document the missing-data rule before analysis.")
if (!all(d$retargeted %in% c("Yes", "No")) || !all(d$converted %in% c("Yes", "No"))) stop("Unexpected treatment or outcome coding.")

d$treatment <- as.integer(d$retargeted == "Yes")
d$converted_num <- as.integer(d$converted == "Yes")
d$organic_num <- as.integer(d$organic_revisit == "Yes")
control <- d$treatment == 0
treated <- d$treatment == 1
q <- mean(d$treatment)
cost <- 1.50
margin <- 45
break_even <- cost / margin

proportion <- function(y) mean(y)
se_difference <- function(y, z) {
  n1 <- length(y); n0 <- length(z)
  sqrt(stats::var(y) / n1 + stats::var(z) / n0)
}
estimate_difference <- function(y, z, label = "") {
  est <- mean(y) - mean(z)
  se <- se_difference(y, z)
  c(label = label, n_treat = length(y), n_control = length(z),
    rate_treat = mean(y), rate_control = mean(z), uplift = est, se = se,
    ci_low = est - 1.96 * se, ci_high = est + 1.96 * se)
}

# Unadjusted ITT point estimate and HC2 robust standard error.
primary <- lm(converted_num ~ treatment, data = d)
primary_vcov <- sandwich::vcovHC(primary, type = "HC2")
ate <- unname(coef(primary)[["treatment"]])
ate_se <- sqrt(primary_vcov["treatment", "treatment"])
ate_ci <- ate + c(-1, 1) * 1.96 * ate_se
z0 <- ate / ate_se
z_be <- (ate - break_even) / ate_se
p_positive <- stats::pnorm(z0, lower.tail = FALSE)
p_above_break_even <- stats::pnorm(z_be, lower.tail = FALSE)
net <- margin * ate - cost
net_ci <- margin * ate_ci - cost
net_roi <- net / cost
net_roi_ci <- net_ci / cost

primary_result <- data.frame(
  metric = c("N", "Treatment share", "Treatment conversion", "Control conversion", "ITT uplift", "ITT 95% CI low", "ITT 95% CI high", "Break-even uplift", "One-sided p: uplift > 0", "One-sided p: uplift > break-even", "Net contribution per targeted shopper", "Net contribution 95% CI low", "Net contribution 95% CI high", "Net ROI", "Net ROI 95% CI low", "Net ROI 95% CI high", "Estimated share of treated orders incremental"),
  value = c(nrow(d), q, mean(d$converted_num[treated]), mean(d$converted_num[control]), ate, ate_ci[1], ate_ci[2], break_even, p_positive, p_above_break_even, net, net_ci[1], net_ci[2], net_roi, net_roi_ci[1], net_roi_ci[2], ate / mean(d$converted_num[treated]))
)
write.csv(primary_result, file.path(output_dir, "primary_itt_economics.csv"), row.names = FALSE)

# Use centered baseline covariates and interact them with assignment. The
# treatment coefficient then compares average predictions over the same cohort.
baseline_covariates <- model.matrix(
  ~ customer_type + breuninger_card + app_user + traffic_source + brand_tier +
    cart_abandoned + sessions_7d + days_since_last_visit, data = d
)[, -1, drop = FALSE]
centered_covariates <- scale(baseline_covariates, center = TRUE, scale = FALSE)
adjusted <- lm(d$converted_num ~ d$treatment * centered_covariates)
adjusted_vcov <- sandwich::vcovHC(adjusted, type = "HC2")
adjusted_ate <- unname(coef(adjusted)[["d$treatment"]])
adjusted_se <- sqrt(adjusted_vcov["d$treatment", "d$treatment"])
robustness_ate <- c(ate, adjusted_ate)
robustness_se <- c(ate_se, adjusted_se)
write.csv(data.frame(
  specification = c("Unadjusted ITT", "Baseline-adjusted ITT"),
  uplift = robustness_ate,
  ci_low = robustness_ate - qnorm(0.975) * robustness_se,
  ci_high = robustness_ate + qnorm(0.975) * robustness_se,
  p_above_break_even = pnorm((robustness_ate - break_even) / robustness_se,
                             lower.tail = FALSE)
), file.path(output_dir, "itt_robustness.csv"), row.names = FALSE)

# Randomization balance using absolute standardized mean differences.
pre_treatment <- c("gender", "age", "customer_type", "breuninger_card", "past_orders_12m", "return_rate", "newsletter", "app_user", "device", "traffic_source", "category", "brand_tier", "sale_items_viewed", "sessions_7d", "pages_viewed", "time_on_site_min", "days_since_last_visit", "cart_abandoned", "cart_items", "cart_value", "near_store")
numeric_vars <- pre_treatment[vapply(d[pre_treatment], is.numeric, logical(1))]
categorical_vars <- setdiff(pre_treatment, numeric_vars)
balance_rows <- list()
for (v in numeric_vars) {
  x1 <- d[[v]][treated]; x0 <- d[[v]][control]
  pooled_sd <- sqrt(((length(x1)-1)*var(x1) + (length(x0)-1)*var(x0)) / (length(x1)+length(x0)-2))
  smd <- if (pooled_sd == 0) 0 else (mean(x1)-mean(x0))/pooled_sd
  balance_rows[[length(balance_rows)+1]] <- data.frame(variable=v, level="", smd=smd, abs_smd=abs(smd))
}
for (v in categorical_vars) {
  lvls <- sort(unique(d[[v]]))
  for (lvl in lvls) {
    p1 <- mean(d[[v]][treated] == lvl); p0 <- mean(d[[v]][control] == lvl)
    pp <- (sum(d[[v]][treated] == lvl) + sum(d[[v]][control] == lvl)) / nrow(d)
    denom <- sqrt(pp * (1-pp))
    smd <- if (denom == 0) 0 else (p1-p0)/denom
    balance_rows[[length(balance_rows)+1]] <- data.frame(variable=v, level=lvl, smd=smd, abs_smd=abs(smd))
  }
}
balance <- do.call(rbind, balance_rows)
write.csv(balance[order(-balance$abs_smd), ], file.path(output_dir, "randomization_balance.csv"), row.names = FALSE)

# Business-readable segment families. The exploratory omnibus interaction tests
# are adjusted together with Holm; within-segment estimates remain exploratory.
segments <- c("customer_type", "breuninger_card", "brand_tier", "app_user", "traffic_source", "sale_items_viewed", "cart_abandoned", "device", "category", "gender", "newsletter", "near_store")
interaction_tests <- list(); segment_rows <- list()
for (v in segments) {
  d[[v]] <- factor(d[[v]])
  m <- lm(stats::as.formula(paste0("converted_num ~ treatment * `", v, "`")), data=d)
  X <- model.matrix(m)
  term_labels <- attr(terms(m), "term.labels")
  ix_term <- which(term_labels %in% c(paste0("treatment:", v), paste0(v, ":treatment")))
  ix <- which(attr(X, "assign") %in% ix_term)
  b <- coef(m)[ix]
  V <- sandwich::vcovHC(m, type="HC2")[ix, ix, drop=FALSE]
  w <- as.numeric(t(b) %*% solve(V, b))
  df_w <- length(ix)
  p_w <- stats::pchisq(w, df=df_w, lower.tail=FALSE)
  interaction_tests[[length(interaction_tests)+1]] <- data.frame(variable=v, interaction_df=df_w, wald_chisq=w, p_value=p_w)

  for (lvl in levels(d[[v]])) {
    in_level <- d[[v]] == lvl
    yy1 <- d$converted_num[in_level & treated]
    yy0 <- d$converted_num[in_level & control]
    out <- estimate_difference(yy1, yy0)
    uplift <- as.numeric(out[["uplift"]])
    segment_rows[[length(segment_rows)+1]] <- data.frame(
      segment_variable=v, segment_level=lvl,
      n_treat=as.integer(out[["n_treat"]]), n_control=as.integer(out[["n_control"]]),
      rate_treat=as.numeric(out[["rate_treat"]]), rate_control=as.numeric(out[["rate_control"]]),
      uplift=uplift, ci_low=as.numeric(out[["ci_low"]]), ci_high=as.numeric(out[["ci_high"]]),
      net_eur_per_target=margin*uplift-cost,
      net_ci_low=margin*as.numeric(out[["ci_low"]])-cost,
      net_ci_high=margin*as.numeric(out[["ci_high"]])-cost,
      net_roi=(margin*uplift-cost)/cost
    )
  }
}
interaction_table <- do.call(rbind, interaction_tests)
interaction_table$p_holm <- stats::p.adjust(interaction_table$p_value, method="holm")
write.csv(interaction_table, file.path(output_dir, "segment_interactions_holm.csv"), row.names=FALSE)
segment_table <- do.call(rbind, segment_rows)
write.csv(segment_table, file.path(output_dir, "segment_economics_exploratory.csv"), row.names=FALSE)

# Translate a small set of business-readable, pre-treatment targeting rules into
# experimental policy value. These are exploratory because they are selected and
# evaluated on the same simulated sample; do not treat them as prospective proof.
policy_flags <- list(
  "Retarget all"=rep(TRUE, nrow(d)),
  "New shoppers"=d$customer_type == "New",
  "No Breuninger Card"=d$breuninger_card == "No",
  "Social traffic"=d$traffic_source == "Social"
)
policy_rows <- list()
policy_p <- numeric(length(policy_flags))
policy_idx <- 0L
for (nm in names(policy_flags)) {
  policy_idx <- policy_idx + 1L
  eligible <- policy_flags[[nm]]
  y1 <- d$converted_num[eligible & treated]
  y0 <- d$converted_num[eligible & control]
  out <- estimate_difference(y1, y0)
  coverage <- mean(eligible)
  uplift <- as.numeric(out[["uplift"]]); lo <- as.numeric(out[["ci_low"]]); hi <- as.numeric(out[["ci_high"]])
  se <- as.numeric(out[["se"]])
  policy_p[[policy_idx]] <- stats::pnorm((uplift-break_even)/se, lower.tail=FALSE)
  policy_rows[[length(policy_rows)+1]] <- data.frame(
    targeting_rule=nm, eligible_n=sum(eligible), coverage=coverage,
    n_treat=as.integer(out[["n_treat"]]), n_control=as.integer(out[["n_control"]]),
    treat_conversion=as.numeric(out[["rate_treat"]]), control_conversion=as.numeric(out[["rate_control"]]),
    uplift=uplift, uplift_ci_low=lo, uplift_ci_high=hi,
    net_eur_per_target=margin*uplift-cost,
    net_eur_per_1000_pool=1000*coverage*(margin*uplift-cost),
    net_ci_low_per_1000_pool=1000*coverage*(margin*lo-cost),
    net_ci_high_per_1000_pool=1000*coverage*(margin*hi-cost),
    p_profitable_one_sided=policy_p[[policy_idx]]
  )
}
policy_table <- do.call(rbind, policy_rows)
policy_table$p_profitable_holm <- stats::p.adjust(policy_p, method="holm")
write.csv(policy_table, file.path(output_dir, "targeting_policy_value_exploratory.csv"), row.names=FALSE)

# Document nested segment membership so overlapping rules are not double-counted.
overlap <- data.frame(
  rule="New shoppers AND no Breuninger Card",
  eligible_n=sum(d$customer_type == "New" & d$breuninger_card == "No"),
  new_n=sum(d$customer_type == "New"),
  cardless_n=sum(d$breuninger_card == "No")
)
overlap$new_are_all_cardless <- overlap$eligible_n == overlap$new_n
write.csv(overlap, file.path(output_dir, "segment_overlap.csv"), row.names=FALSE)

# Cannibalisation diagnostic: a randomized effect on organic revisit is measurable,
# but it is not itself an order-level decomposition of cannibalised sales.
organic <- lm(organic_num ~ treatment, data=d)
organic_vcov <- sandwich::vcovHC(organic, type="HC2")
organic_effect <- unname(coef(organic)[["treatment"]])
organic_se <- sqrt(organic_vcov["treatment", "treatment"])
organic_result <- data.frame(
  metric=c("Treatment organic revisit", "Control organic revisit", "Difference", "95% CI low", "95% CI high"),
  value=c(mean(d$organic_num[treated]), mean(d$organic_num[control]), organic_effect, organic_effect-1.96*organic_se, organic_effect+1.96*organic_se)
)
write.csv(organic_result, file.path(output_dir, "organic_revisit_diagnostic.csv"), row.names=FALSE)

# Approximate planning calculation: one-sided alpha=5%, power=80%, current 70/30
# assignment share, normal approximation for a two-proportion risk difference.
required_n <- function(p_t, p_c, delta_vs_null, treat_share=q, alpha=.05, power=.80) {
  za <- stats::qnorm(1-alpha)
  zb <- stats::qnorm(power)
  variance_factor <- p_t*(1-p_t)/treat_share + p_c*(1-p_c)/(1-treat_share)
  ceiling((za+zb)^2 * variance_factor / delta_vs_null^2)
}
new_group <- subset(segment_table, segment_variable == "customer_type" & segment_level == "New")
planning <- data.frame(
  scenario=c("Overall uplift over zero", "Overall profitability above break-even", "New shoppers profitability above break-even"),
  assumed_control_rate=c(mean(d$converted_num[control]), mean(d$converted_num[control]), as.numeric(new_group$rate_control)),
  assumed_treatment_rate=c(mean(d$converted_num[treated]), mean(d$converted_num[treated]), as.numeric(new_group$rate_treat)),
  target_effect=c(0, break_even, break_even),
  n_total_approx=c(
    required_n(mean(d$converted_num[treated]), mean(d$converted_num[control]), ate, alpha=.025),
    required_n(mean(d$converted_num[treated]), mean(d$converted_num[control]), ate-break_even),
    required_n(as.numeric(new_group$rate_treat), as.numeric(new_group$rate_control), as.numeric(new_group$uplift)-break_even)
  )
)
planning$n_treatment_approx <- ceiling(planning$n_total_approx * q)
planning$n_control_approx <- planning$n_total_approx - planning$n_treatment_approx
write.csv(planning, file.path(output_dir, "sample_size_planning_approx.csv"), row.names=FALSE)

# Implied commercial thresholds from the supplied economics, without inventing
# alternative costs or margins.
thresholds <- data.frame(
  measure=c("Break-even uplift at supplied assumptions", "Max cost per shopper at point-estimate uplift", "Max cost per shopper at 95% CI lower bound", "Required margin at supplied cost and point-estimate uplift", "Required margin at supplied cost and 95% CI lower bound"),
  value=c(break_even, margin*ate, margin*ate_ci[1], cost/ate, cost/ate_ci[1]),
  unit=c("uplift", "EUR/shopper", "EUR/shopper", "EUR/order", "EUR/order")
)
write.csv(thresholds, file.path(output_dir, "commercial_thresholds.csv"), row.names=FALSE)

cat("Analysis completed\n")
cat("N:", nrow(d), " Treatment:", sum(treated), " Control:", sum(control), " Missing:", sum(is.na(d)), " Unique IDs:", length(unique(d$customer_id)), "\n")
cat(sprintf("ITT uplift %.4f pp; 95%% CI [%.4f, %.4f] pp\n", 100*ate, 100*ate_ci[1], 100*ate_ci[2]))
cat(sprintf("Break-even %.4f pp; one-sided p(effect > break-even)=%.4g\n", 100*break_even, p_above_break_even))
cat(sprintf("Net EUR/target %.4f; 95%% CI [%.4f, %.4f]; net ROI %.1f%%\n", net, net_ci[1], net_ci[2], 100*net_roi))
cat("Max absolute pre-treatment SMD:", max(balance$abs_smd), "\n")
cat("Results directory:", normalizePath(output_dir), "\n")
