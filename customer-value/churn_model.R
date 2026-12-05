# Chapter 9: predicting which book club members will leave.
# Run from inside the customer-value folder:  Rscript churn_model.R
# Needs data from churn_simulate.R.
suppressPackageStartupMessages(library(dplyr))
dir.create("figures", showWarnings = FALSE)

s24 <- read.csv("data/churn_2024.csv")
s25 <- read.csv("data/churn_2025.csv")
test <- filter(s25, offer == 0)          # out-of-time test: next year's members, no offer
truth <- read.csv("data/churn_truth.csv")

auc <- function(p, y) {                  # probability a churner outranks a stayer
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
top_decile_lift <- function(p, y) {
  cut <- quantile(p, 0.9)
  mean(y[p >= cut]) / mean(y)
}
report <- function(label, p, y) {
  cat(sprintf("%-38s AUC %.3f   top-decile lift %.2f\n", label, auc(p, y), top_decile_lift(p, y)))
}

f_clean <- churned ~ I(tenure == 1) + I(tenure == 2) + I(pmax(tenure - 2, 0)) +
  books_12m + months_since_purchase + autorenew + discount_join +
  service_contacts + logins_q4

# ---- 1. The assistant's first model: every column in the file ----
f_leak <- update(f_clean, . ~ . + days_since_last_login)
m_leak <- glm(f_leak, data = s24, family = binomial)
report("Leaky model, 2024 training data", fitted(m_leak), s24$churned)
report("Leaky model, 2025 pull (Mar 2026)", predict(m_leak, test, type = "response"), test$churned)
# at decision time (Dec 31) the field holds days since last login as of that date
deploy <- mutate(test, days_since_last_login = days_since_login_dec31)
report("Leaky model, as deployed on Dec 31", predict(m_leak, deploy, type = "response"), test$churned)
cat(sprintf("Coefficient on days_since_last_login: %.3f per day\n",
            coef(m_leak)["days_since_last_login"]))
cat("Median days since last login, 2024 pull: stayed",
    median(s24$days_since_last_login[s24$churned == 0]), " left",
    median(s24$days_since_last_login[s24$churned == 1]), "\n\n")

# ---- 2. The repaired model: only what is known on Dec 31 ----
m_clean <- glm(f_clean, data = s24, family = binomial)
report("Clean model, 2024 training data", fitted(m_clean), s24$churned)
report("Clean model, 2025 members", predict(m_clean, test, type = "response"), test$churned)
m_clean2 <- update(m_clean, . ~ . + days_since_login_dec31)
report("Clean + Dec 31 login recency, 2025", predict(m_clean2, test, type = "response"), test$churned)

est <- coef(m_clean)
tv  <- setNames(truth$value, truth$parameter)
cmp <- data.frame(term = c("intercept", "first renewal", "second renewal", "per year after 2",
                           "per book", "per month since purchase", "auto-renew",
                           "joined on discount", "per service contact", "per Q4 login"),
                  estimate = round(unname(est), 3),
                  true = unname(tv[c("intercept", "tenure1", "tenure2", "tenure_trend",
                                     "books_12m", "months_since", "autorenew",
                                     "discount_join", "service_contact", "logins_q4")]))
print(cmp, row.names = FALSE)

# calibration: predicted versus actual churn by decile, 2025 members
test$p <- predict(m_clean, test, type = "response")
cal <- test %>% mutate(decile = ntile(p, 10)) %>% group_by(decile) %>%
  summarise(predicted = mean(p), actual = mean(churned), .groups = "drop")
print(as.data.frame(cal), digits = 3, row.names = FALSE)

saveRDS(list(m_clean = m_clean, m_leak = m_leak), "data/churn_models.rds")
