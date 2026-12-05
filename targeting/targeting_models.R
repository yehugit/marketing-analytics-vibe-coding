# targeting_models.R -- propensity models, uplift models, and the profit of each
# targeting rule for Thistlewood Pantry's October test mailing.
# Run from this folder after ch06_simulate.R. Plain ASCII.
suppressPackageStartupMessages({library(dplyr); library(randomForest)})
orders  <- read.csv("data/orders.csv", stringsAsFactors = FALSE)
orders$order_date <- as.Date(orders$order_date)
lines   <- read.csv("data/order_lines.csv")
products <- read.csv("data/products.csv", stringsAsFactors = FALSE)
mailing <- read.csv("data/test_mailing.csv", stringsAsFactors = FALSE)
analysis_date <- as.Date("2025-09-30")

# ---- customer features as of the analysis date ----
cat_share <- lines %>%
  inner_join(products %>% select(product_id, category), by = "product_id") %>%
  inner_join(orders %>% select(order_id, customer_id), by = "order_id") %>%
  group_by(customer_id) %>%
  summarise(share_pasta    = mean(category == "Pasta and Sauces"),
            share_cookware = mean(category == "Cookware"), .groups = "drop")
feat <- orders %>% group_by(customer_id) %>%
  summarise(last_order = max(order_date), first_order = min(order_date),
            n_orders = n(), spend = sum(order_total), .groups = "drop") %>%
  mutate(recency_days    = as.numeric(analysis_date - last_order),
         tenure_years    = as.numeric(analysis_date - first_order) / 365.25,
         orders_per_year = n_orders / tenure_years,
         avg_order       = spend / n_orders) %>%
  left_join(cat_share, by = "customer_id") %>%
  inner_join(mailing, by = "customer_id") %>%
  select(customer_id, mailed, ordered, recency_days, tenure_years,
         orders_per_year, n_orders, avg_order, share_pasta, share_cookware)

# ---- split: half to build models, half to evaluate them (within each arm) ----
set.seed(808)
feat <- feat %>% group_by(mailed) %>%
  mutate(half = ifelse(sample(n()) <= n() / 2, "build", "eval")) %>% ungroup()
write.csv(feat %>% select(customer_id, half), "data/split.csv", row.names = FALSE)
cat("Customers:", nrow(feat), " mailed:", sum(feat$mailed),
    " held out:", sum(1 - feat$mailed), "\n")
print(table(feat$half, feat$mailed))

fml <- ordered ~ recency_days + tenure_years + orders_per_year + n_orders +
  avg_order + share_pasta + share_cookware
build_t <- feat %>% filter(half == "build", mailed == 1)
eval_t  <- feat %>% filter(half == "eval",  mailed == 1)

# ---- propensity models, fitted on mailed customers ----
logit <- glm(fml, data = build_t, family = binomial)
print(round(summary(logit)$coefficients, 4))
set.seed(11)
rf <- randomForest(factor(ordered) ~ recency_days + tenure_years + orders_per_year +
                     n_orders + avg_order + share_pasta + share_cookware,
                   data = build_t, ntree = 500, nodesize = 25)
eval_t$p_logit <- predict(logit, eval_t, type = "response")
eval_t$p_rf    <- predict(rf, eval_t, type = "prob")[, "1"]

gains <- function(score, y, k = 10) {
  d <- data.frame(score = score, y = y) %>% arrange(desc(score)) %>%
    mutate(decile = ceiling(row_number() / n() * k))
  d %>% group_by(decile) %>% summarise(n = n(), rate = mean(y), resp = sum(y), .groups = "drop") %>%
    mutate(cum_share = cumsum(resp) / sum(resp), lift = rate / mean(d$y))
}
g_l <- gains(eval_t$p_logit, eval_t$ordered)
g_r <- gains(eval_t$p_rf, eval_t$ordered)
cat("\nGains, logistic regression (evaluation half, mailed customers)\n")
print(as.data.frame(g_l %>% mutate(across(c(rate, cum_share, lift), ~ round(.x, 3)))))
cat("\nGains, random forest\n")
print(as.data.frame(g_r %>% mutate(across(c(rate, cum_share, lift), ~ round(.x, 3)))))
auc <- function(s, y) { r <- rank(s); n1 <- sum(y); n0 <- sum(1 - y)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0) }
cat("AUC logistic:", round(auc(eval_t$p_logit, eval_t$ordered), 3),
    " random forest:", round(auc(eval_t$p_rf, eval_t$ordered), 3), "\n")

# ---- uplift: two-model approach ----
build_c <- feat %>% filter(half == "build", mailed == 0)
m_t <- glm(fml, data = build_t, family = binomial)
m_c <- glm(fml, data = build_c, family = binomial)
# single model with treatment interactions. Every measure is interacted with the
# mailing, so this equals two separate regressions on the same three measures (checked
# below); it differs from the two-model version only in its measures (3 transformed
# instead of 7 raw), not by pooling information between the arms.
feat$lrec  <- log1p(feat$recency_days)
feat$lfreq <- log(feat$orders_per_year)
build_all <- feat %>% filter(half == "build")
m_int <- glm(ordered ~ (lrec + lfreq + I(lrec^2)) * mailed, data = build_all, family = binomial)
print(round(summary(m_int)$coefficients, 3))
pred_uplift <- function(m, d) { d1 <- d; d1$mailed <- 1; d0 <- d; d0$mailed <- 0
  predict(m, d1, type = "response") - predict(m, d0, type = "response") }
m_t3 <- glm(ordered ~ lrec + lfreq + I(lrec^2), data = filter(build_all, mailed == 1), family = binomial)
m_c3 <- glm(ordered ~ lrec + lfreq + I(lrec^2), data = filter(build_all, mailed == 0), family = binomial)
up_separate <- predict(m_t3, feat, type = "response") - predict(m_c3, feat, type = "response")
cat("Largest gap, interaction model vs separate regressions on its measures:",
    format(max(abs(up_separate - pred_uplift(m_int, feat))), digits = 7), "\n")
ev <- feat %>% filter(half == "eval")
ev$uplift_int <- pred_uplift(m_int, ev)
ev$p_treat   <- predict(m_t, ev, type = "response")
ev$p_control <- predict(m_c, ev, type = "response")
ev$uplift    <- ev$p_treat - ev$p_control
ev$propensity <- predict(logit, ev, type = "response")

# Qini-style curve on the evaluation half: incremental orders in the top share
# = orders among treated - orders among control * (n treated / n control)
qini <- function(score, d, shares = seq(0.1, 1, 0.1)) {
  o <- order(-score)
  sapply(shares, function(s) {
    top <- d[o[seq_len(round(s * nrow(d)))], ]
    nt <- sum(top$mailed); nc <- sum(1 - top$mailed)
    if (nc == 0) return(NA)
    sum(top$ordered[top$mailed == 1]) - sum(top$ordered[top$mailed == 0]) * nt / nc
  })
}
set.seed(3)
qi <- data.frame(share = seq(0.1, 1, 0.1),
                 two_model    = qini(ev$uplift, ev),
                 interaction  = qini(ev$uplift_int, ev),
                 propensity   = qini(ev$propensity, ev),
                 random       = qini(runif(nrow(ev)), ev))
cat("\nIncremental orders among treated customers in the top share (evaluation half)\n")
print(round(qi, 1))

# ---- the truth: incremental profit of each rule over all 6,000 customers ----
truth <- read.csv("data/truth_customers_reader.csv", stringsAsFactors = FALSE)   # true values from the simulation
allc <- feat %>% inner_join(truth %>% select(customer_id, p_base, p_lift), by = "customer_id")
allc$propensity <- predict(logit, allc, type = "response")
allc$uplift     <- predict(m_t, allc, type = "response") - predict(m_c, allc, type = "response")
allc$rf_prop    <- predict(rf, allc, type = "prob")[, "1"]
allc$uplift_int <- pred_uplift(m_int, allc)
profit <- 18; cost <- 1
rule_value <- function(sel) c(mailed = sum(sel),
  incremental_orders = round(sum(allc$p_lift[sel]), 1),
  incremental_profit = round(sum(allc$p_lift[sel]) * profit - sum(sel) * cost, 0))
top_share <- function(score, s) rank(-score, ties.method = "first") <= s * nrow(allc)
rules <- rbind(
  mail_everyone      = rule_value(rep(TRUE, nrow(allc))),
  top30_propensity   = rule_value(top_share(allc$propensity, 0.3)),
  top30_rf           = rule_value(top_share(allc$rf_prop, 0.3)),
  recency_4_or_5     = rule_value(ntile(-allc$recency_days, 5) >= 4),
  top30_two_model    = rule_value(top_share(allc$uplift, 0.3)),
  two_model_above    = rule_value(allc$uplift > cost / profit),
  top30_interaction  = rule_value(top_share(allc$uplift_int, 0.3)),
  interaction_above  = rule_value(allc$uplift_int > cost / profit),
  true_best          = rule_value(allc$p_lift > cost / profit))
print(rules)
cat("Customers whose true incremental response exceeds break-even:",
    sum(allc$p_lift > cost / profit), "\n")
cat("Correlation of propensity with true uplift:", round(cor(allc$propensity, allc$p_lift), 3),
    " with true baseline:", round(cor(allc$propensity, allc$p_base), 3), "\n")
cat("Correlation with true uplift: two-model", round(cor(allc$uplift, allc$p_lift), 3),
    " interaction model", round(cor(allc$uplift_int, allc$p_lift), 3), "\n")

# ---- planted error: an uplift model "validated" without the control group ----
ev$up_dec <- ntile(-ev$uplift_int, 10)
naive <- ev %>% filter(mailed == 1) %>% group_by(up_dec) %>%
  summarise(n = n(), response_rate = round(mean(ordered), 3), .groups = "drop")
cat("\nResponse rate of MAILED customers by uplift decile (no control comparison)\n")
print(as.data.frame(naive))
honest <- ev %>% group_by(up_dec) %>%
  summarise(rate_mailed = mean(ordered[mailed == 1]), rate_held = mean(ordered[mailed == 0]),
            n_held = sum(mailed == 0), .groups = "drop") %>%
  mutate(diff = rate_mailed - rate_held)
cat("\nMailed versus held-out response by uplift decile (evaluation half)\n")
print(as.data.frame(honest %>% mutate(across(where(is.double), ~ round(.x, 3)))))

curve <- function(score, label) { o <- order(-score)
  data.frame(n_mailed = seq_along(o), profit = cumsum(allc$p_lift[o] * profit - cost), ranking = label) }
curves <- bind_rows(curve(allc$propensity, "Propensity to order"),
                    curve(allc$uplift_int, "Modeled uplift"),
                    curve(allc$p_lift, "True uplift (unknowable)"))
saveRDS(curves, "data/profit_curves.rds")
cat("Best point on each curve:\n")
print(curves %>% group_by(ranking) %>% slice_max(profit, n = 1, with_ties = FALSE) %>% as.data.frame())
saveRDS(list(g_l = g_l, g_r = g_r, qi = qi, rules = rules), "data/targeting_models.rds")
