#!/usr/bin/env Rscript

# Compare targeting rules on the same evaluation portion of the randomized case.
args <- commandArgs(trailingOnly = TRUE)
input <- if (length(args) >= 1) args[[1]] else
  "/Users/txy/Desktop/DSBA/Market Analytics/Term Project/3/breuninger_retargeting.csv"
output <- if (length(args) >= 2) args[[2]] else "topic3_experiment_validation/results"
model_file <- if (length(args) >= 3) args[[3]] else NULL
split_file <- if (length(args) >= 4) args[[4]] else NULL
dir.create(output, recursive = TRUE, showWarnings = FALSE)

data <- read.csv(input, colClasses = c(customer_id = "character"))
features <- c("customer_type", "breuninger_card", "app_user", "newsletter",
              "traffic_source", "brand_tier", "cart_abandoned", "sessions_7d",
              "days_since_last_visit")
required <- c("customer_id", "retargeted", "clicked", "converted", features)
if (!all(required %in% names(data)) || anyNA(data[required]) ||
    any(!nzchar(data$customer_id)) || anyDuplicated(data$customer_id)) {
  stop("The case data must have one row per customer and all required fields.")
}
for (column in c("retargeted", "clicked", "converted", "breuninger_card", "app_user",
                 "newsletter", "cart_abandoned")) {
  data[[column]] <- as.character(data[[column]])
  data[[column]][data[[column]] == "0"] <- "No"
  data[[column]][data[[column]] == "1"] <- "Yes"
  if (!all(data[[column]] %in% c("Yes", "No"))) {
    stop("Expected Yes/No or 1/0 coding for ", column, ".")
  }
}
data <- data[order(data$customer_id, method = "radix"), ]
data$T <- data$retargeted == "Yes"
data$Y <- as.integer(data$converted == "Yes")
data$click <- as.integer(data$clicked == "Yes")

# Keep roughly 30% from each assignment arm for evaluation. Stratify on
# assignment alone and sort by ID before splitting to make row order immaterial.
set.seed(31203)
evaluation_rows <- unlist(lapply(split(seq_len(nrow(data)), data$T), function(rows) {
  rows[sample.int(length(rows), floor(0.30 * length(rows)))]
}), use.names = FALSE)
evaluation <- seq_len(nrow(data)) %in% evaluation_rows
if (!is.null(split_file)) {
  manifest <- read.csv(split_file, colClasses = c(customer_id = "character"))
  if (!all(c("customer_id", "split") %in% names(manifest)) ||
      anyNA(manifest[c("customer_id", "split")]) ||
      anyDuplicated(manifest$customer_id) ||
      !setequal(manifest$customer_id, data$customer_id) ||
      !all(manifest$split %in% c("train", "evaluation"))) {
    stop("Split manifest must assign every source customer once to train or evaluation.")
  }
  evaluation <- manifest$split[match(data$customer_id, manifest$customer_id)] == "evaluation"
}
if (length(unique(data$T[evaluation])) != 2 || !any(!evaluation & data$T)) {
  stop("The split must include both evaluation arms and ad-assigned training shoppers.")
}
write.csv(data.frame(customer_id = data$customer_id,
                     split = ifelse(evaluation, "evaluation", "train")),
          file.path(output, "policy_evaluation_split.csv"), row.names = FALSE)
training <- data[!evaluation & data$T, ]
holdout <- data[evaluation, ]

click_model <- glm(reformulate(features, response = "click"), data = training,
                   family = binomial())
if (!click_model$converged) stop("The baseline click model did not converge.")
click_score <- predict(click_model, newdata = holdout, type = "response")
if (any(!is.finite(click_score))) stop("The baseline returned invalid scores.")

# AUC is a click prediction diagnostic for the assigned ad group only.
ad_click <- holdout$click[holdout$T]
ad_scores <- click_score[holdout$T]
clicks <- sum(ad_click)
nonclicks <- length(ad_click) - clicks
auc <- (sum(rank(ad_scores)[ad_click == 1]) - clicks * (clicks + 1) / 2) /
  (clicks * nonclicks)
write.csv(data.frame(train_treated_n = nrow(training),
                     evaluation_treated_n = length(ad_click),
                     evaluation_clicks = clicks,
                     evaluation_auc = auc),
          file.path(output, "click_baseline_metrics.csv"), row.names = FALSE)

# Use the no-card rule's evaluation audience size as a shared spending cap.
# Scores are computed for everyone, including controls. IDs only break ties.
no_card <- holdout$breuninger_card == "No"
target_n <- sum(no_card)
top_ranked <- function(score, n) {
  seq_along(score) %in% order(-score, holdout$customer_id, method = "radix")[seq_len(n)]
}
rules <- list(
  "No retargeting" = rep(FALSE, nrow(holdout)),
  "Retarget everyone" = rep(TRUE, nrow(holdout)),
  "No Breuninger Card" = no_card,
  "Top baseline click scores" = top_ranked(click_score, target_n)
)
if (!is.null(model_file)) {
  scores <- read.csv(model_file, colClasses = c(customer_id = "character"))
  if (!("customer_id" %in% names(scores)) || anyNA(scores$customer_id) ||
      any(!nzchar(scores$customer_id)) || anyDuplicated(scores$customer_id) ||
      !setequal(scores$customer_id, holdout$customer_id)) {
    stop("Supply exactly one score row for each evaluation customer in the split manifest.")
  }
  scores <- scores[match(holdout$customer_id, scores$customer_id), ]
  supported <- intersect(c("p_click", "p_convert_treated", "p_convert_control"), names(scores))
  for (column in supported) {
    score <- scores[[column]]
    if (!is.numeric(score) || any(!is.finite(score) | score < 0 | score > 1)) {
      stop("Expected probability scores from 0 to 1 in ", column, ".")
    }
  }
  if ("p_click" %in% supported) {
    rules[["Top teammate click scores"]] <- top_ranked(scores$p_click, target_n)
  }
  if (all(c("p_convert_treated", "p_convert_control") %in% supported)) {
    uplift <- scores$p_convert_treated - scores$p_convert_control
    rules[["Top teammate uplift scores"]] <- top_ranked(uplift, target_n)
  } else if (length(intersect(c("p_convert_treated", "p_convert_control"), supported))) {
    stop("The uplift comparison needs both conversion probability columns.")
  }
  if (length(rules) == 4) stop("Supply click scores, both conversion probabilities, or both.")
}

margin <- 45
cost <- 1.50
treatment_n <- sum(holdout$T)
control_n <- sum(!holdout$T)

# Estimate contribution relative to no ads using coverage times the difference
# in observed conversion rates within the target audience. The influence terms
# allow paired comparisons because the rules share the same experiment rows.
policy_value <- function(target) {
  coverage <- mean(target)
  zero <- rep(0, length(target))
  treated <- target & holdout$T
  control <- target & !holdout$T
  if (!any(target)) {
    return(list(coverage = 0, treated = 0L, control = 0L, uplift = NA_real_,
                orders = 0, value = 0, contribution_per_target = NA_real_,
                treated_if = zero[holdout$T], control_if = zero[!holdout$T]))
  }
  if (sum(treated) < 2 || sum(control) < 2) {
    stop("The target rule needs at least two evaluation shoppers in each arm.")
  }
  y1 <- holdout$Y[holdout$T]
  y0 <- holdout$Y[!holdout$T]
  g1 <- target[holdout$T]
  g0 <- target[!holdout$T]
  rate1 <- mean(holdout$Y[treated])
  rate0 <- mean(holdout$Y[control])
  uplift <- rate1 - rate0
  # Conditional on the evaluation audience's observed coverage, the cost term
  # is fixed. Each arm's ratio-estimator residual supplies its variance.
  list(coverage = coverage, treated = sum(treated), control = sum(control),
       uplift = uplift, orders = 1000 * coverage * uplift,
       value = 1000 * coverage * (margin * uplift - cost),
       contribution_per_target = margin * uplift - cost,
       treated_if = 1000 * coverage * margin * g1 * (y1 - rate1) / mean(g1),
       control_if = -1000 * coverage * margin * g0 * (y0 - rate0) / mean(g0))
}
limits <- function(value, treated_if, control_if) {
  se <- sqrt(var(treated_if) / treatment_n + var(control_if) / control_n)
  value + c(-1, 1) * qnorm(0.975) * se
}
values <- lapply(rules, policy_value)
summaries <- lapply(names(values), function(name) {
  result <- values[[name]]
  ci <- limits(result$value, result$treated_if, result$control_if)
  data.frame(policy = name, evaluation_n = nrow(holdout),
             target_n = sum(rules[[name]]), target_share = result$coverage,
             target_treated_n = result$treated, target_control_n = result$control,
             conversion_uplift = result$uplift,
             incremental_orders_per_1000 = result$orders,
             spend_eur_per_1000 = 1000 * result$coverage * cost,
             net_eur_per_target = result$contribution_per_target,
             net_eur_per_1000 = result$value,
             net_eur_per_1000_ci_low = ci[1], net_eur_per_1000_ci_high = ci[2])
})
prefix <- if (is.null(model_file)) "baseline" else "teammate"
write.csv(do.call(rbind, summaries),
          file.path(output, paste0(prefix, "_policy_values.csv")), row.names = FALSE)

reference <- values[["No Breuninger Card"]]
comparison_names <- setdiff(names(values), c("No Breuninger Card", "No retargeting"))
comparisons <- lapply(comparison_names, function(name) {
  other <- values[[name]]
  delta <- reference$value - other$value
  ci <- limits(delta, reference$treated_if - other$treated_if,
               reference$control_if - other$control_if)
  data.frame(reference = "No Breuninger Card", comparator = name,
             same_target_count = other$coverage == reference$coverage,
             difference_eur_per_1000 = delta,
             ci_low = ci[1], ci_high = ci[2])
})
write.csv(do.call(rbind, comparisons),
          file.path(output, paste0(prefix, "_policy_comparisons.csv")), row.names = FALSE)

# Sample size scenarios for a future 50/50 test in the no-card population.
no_card_control <- mean(data$Y[data$breuninger_card == "No" & !data$T])
planning_uplift <- c(0.045, 0.050, 0.060)
planned_treated_rate <- no_card_control + planning_uplift
variance <- 2 * (no_card_control * (1 - no_card_control) +
                 planned_treated_rate * (1 - planned_treated_rate))
n_per_arm <- ceiling((qnorm(0.95) + qnorm(0.80))^2 * variance /
                       (planning_uplift - cost / margin)^2 / 2)
planning <- data.frame(assumed_control_conversion = no_card_control,
                       assumed_uplift = planning_uplift, threshold = cost / margin,
                       allocation_treatment_share = 0.50, one_sided_alpha = 0.05,
                       power = 0.80, n_per_arm = n_per_arm, n_total = 2L * n_per_arm)
write.csv(planning, file.path(output, "no_card_pilot_planning.csv"), row.names = FALSE)

cat(sprintf("Evaluation: %d shoppers (%d ad, %d control). Click baseline AUC: %.3f.\n",
            nrow(holdout), treatment_n, control_n, auc))
