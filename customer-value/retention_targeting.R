# Chapter 9: whom to offer a retention credit, and what members are worth.
# Run from inside the customer-value folder:  Rscript retention_targeting.R
# Needs data from churn_simulate.R and models from churn_model.R.
suppressPackageStartupMessages({library(dplyr); library(ggplot2)})

s25   <- read.csv("data/churn_2025.csv")
s26   <- read.csv("data/churn_2026_decision.csv")
tr26  <- read.csv("data/churn_2026_truth.csv")
truth <- read.csv("data/churn_truth.csv"); tv <- setNames(truth$value, truth$parameter)
m_clean <- readRDS("data/churn_models.rds")$m_clean
credit <- 20; margin <- 70; disc <- 0.10; horizon <- 40

# ---- 1. What the 2025 test says on average ----
ate <- s25 %>% group_by(offer) %>% summarise(n = n(), churn = mean(churned), .groups = "drop")
print(as.data.frame(ate), digits = 3, row.names = FALSE)

# ---- 2. Lifetime value from churn probabilities ----
# A member's churn probability changes with tenure, so project the
# survival curve year by year with the fitted model, holding the other
# features at today's values. Value of renewing = margin now plus the
# discounted margins of later years the member is still there.
value_if_renew <- function(d, prob_fun) {
  v <- rep(margin, nrow(d)); S <- rep(1, nrow(d))
  for (k in 1:horizon) {
    dk <- d; dk$tenure <- d$tenure + k
    S <- S * (1 - prob_fun(dk))
    v <- v + margin * S / (1 + disc)^k
  }
  v
}
p_model <- function(d) predict(m_clean, d, type = "response")
lin_true <- function(d) with(d, tv["intercept"] + tv["tenure1"] * (tenure == 1) +
  tv["tenure2"] * (tenure == 2) + tv["tenure_trend"] * pmax(tenure - 2, 0) +
  tv["books_12m"] * books_12m + tv["months_since"] * months_since_purchase +
  tv["autorenew"] * autorenew + tv["discount_join"] * discount_join +
  tv["service_contact"] * service_contacts + tv["logins_q4"] * logins_q4)
p_true <- function(d) plogis(lin_true(d))

s26$p_risk   <- p_model(s26)
s26$v_hat    <- value_if_renew(s26, p_model)
s26$v_true   <- value_if_renew(s26, p_true)
s26$clv_hat  <- (1 - s26$p_risk) * s26$v_hat          # value today, before the renewal decision
s26$clv_true <- (1 - tr26$p0_true) * s26$v_true

r_bar <- 1 - mean(s26$p_risk)
clv_at_mean <- r_bar * margin / (1 - r_bar / (1 + disc))
cat(sprintf("\nMean predicted churn %.3f; value at the average retention rate $%.2f\n",
            1 - r_bar, clv_at_mean))
clv_const <- function(p) (1 - p) * margin / (1 - (1 - p) / (1 + disc))
cat(sprintf("Average of member values, each at its own rate held constant: $%.2f\n",
            mean(clv_const(s26$p_risk))))
cat(sprintf("Average of member values, rates rising with tenure: estimated $%.2f, true $%.2f\n",
            mean(s26$clv_hat), mean(s26$clv_true)))
top20 <- s26$clv_hat >= quantile(s26$clv_hat, 0.8)
cat(sprintf("Share of total value held by the top fifth of members: %.1f%%\n",
            100 * sum(s26$clv_true[top20]) / sum(s26$clv_true)))

# ---- 3. An uplift model from the randomized test ----
f_up <- churned ~ (I(tenure == 1) + I(tenure == 2) + I(pmax(tenure - 2, 0)) +
  books_12m + months_since_purchase + autorenew + discount_join +
  service_contacts + logins_q4) * offer
m_up <- glm(f_up, data = s25, family = binomial)
s26$p0_hat <- predict(m_up, mutate(s26, offer = 0), type = "response")
s26$p1_hat <- predict(m_up, mutate(s26, offer = 1), type = "response")
# incremental profit of making the offer: members saved times their value,
# minus the credit paid to everyone who renews with the offer
gain <- function(p0, p1, v) (p0 - p1) * v - (1 - p1) * credit
s26$gain_hat  <- gain(s26$p0_hat, s26$p1_hat, s26$v_hat)
s26$gain_true <- gain(tr26$p0_true, tr26$p1_true, s26$v_true)
s26$type <- tr26$type
s26$uplift_true <- tr26$p0_true - tr26$p1_true

# ---- 4. Compare targeting rules against the truth ----
budget <- round(0.2 * nrow(s26))
pick_top <- function(score) rank(-score, ties.method = "first") <= budget
policies <- list(
  "Nobody"                         = rep(FALSE, nrow(s26)),
  "Everybody"                      = rep(TRUE, nrow(s26)),
  "Top 20% by churn risk"          = pick_top(s26$p_risk),
  "Top 20% by expected gain"       = pick_top(s26$gain_hat),
  "Everyone with expected gain > 0" = s26$gain_hat > 0,
  "Best possible (true gain > 0)"  = s26$gain_true > 0)
res <- do.call(rbind, lapply(names(policies), function(nm) {
  t <- policies[[nm]]
  data.frame(policy = nm, offers = sum(t),
             true_profit = round(sum(s26$gain_true[t])),
             saved = round(sum((tr26$p0_true - tr26$p1_true)[t])),
             credits_paid = round(sum((1 - tr26$p1_true)[t]) * credit),
             disengaged_share = if (any(t)) round(mean(s26$type[t] == "disengaged"), 2) else NA)
}))
print(res, row.names = FALSE)

risk_pick <- policies[["Top 20% by churn risk"]]
cat("\nMember types among the 20% at highest risk:\n")
print(round(prop.table(table(s26$type[risk_pick])), 2))
cat("Member types overall:\n"); print(round(prop.table(table(s26$type)), 2))

# true and estimated gain by type
print(as.data.frame(s26 %>% group_by(type) %>%
  summarise(members = n(), risk = mean(p_risk), uplift_true = mean(uplift_true), uplift_hat = mean(p0_hat - p1_hat),
            gain_true = mean(gain_true), gain_hat = mean(gain_hat), .groups = "drop")),
  digits = 3, row.names = FALSE)

# figure: true incremental profit against churn risk
png("figures/fig9_2_risk_vs_gain.png", width = 1800, height = 1200, res = 300)
print(ggplot(s26, aes(p_risk, gain_true, colour = type)) +
  geom_point(alpha = 0.25, size = 0.6) + geom_hline(yintercept = 0) +
  labs(x = "Predicted probability of not renewing", y = "True profit from the offer ($)",
       colour = "Member type") + theme_minimal(base_size = 9))
invisible(dev.off())
saveRDS(list(res = res, s26 = s26), "data/targeting_results.rds")
