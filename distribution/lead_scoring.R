# Chapter 15: business-to-business lead scoring and a leaked predictor.
# Fictional firm; all data simulated (seed 15155).
# Run from inside the distribution folder:  Rscript lead_scoring.R
set.seed(15155)
dir.create("data", showWarnings = FALSE)
n <- 6000
leads <- data.frame(
  employees = round(exp(rnorm(n, 4.5, 1.2))),                  # size of the buying organization
  fit_industry = rbinom(n, 1, 0.35),                            # in a target industry
  web_visits = rpois(n, 3),                                     # visits before the lead form
  contacts = 1 + rpois(n, 0.8),                                 # people from the same account who filled in forms
  source = sample(c("trade show", "webinar", "web form", "partner"), n, replace = TRUE,
                  prob = c(0.2, 0.25, 0.4, 0.15)))
# true probability that the lead becomes a customer within 12 months
lin <- -4.6 + 0.35 * log(leads$employees) + 0.9 * leads$fit_industry + 0.12 * leads$web_visits +
       0.45 * (leads$contacts - 1) + c("trade show" = 0.3, webinar = 0.1, "web form" = 0, partner = 0.6)[leads$source]
leads$p_true <- plogis(lin)
leads$won <- rbinom(n, 1, leads$p_true)
# meetings are recorded during the sales cycle; deals that close accumulate many of them
leads$meetings <- rpois(n, ifelse(leads$won == 1, 4.5, 0.6))
leads$arrival <- sample(1:24, n, replace = TRUE)                # month the lead arrived
write.csv(leads, "data/leads.csv", row.names = FALSE)

train <- leads[leads$arrival <= 18, ]
test  <- leads[leads$arrival > 18, ]

fml_leak  <- won ~ log(employees) + fit_industry + web_visits + contacts + source + meetings
fml_clean <- won ~ log(employees) + fit_industry + web_visits + contacts + source
m_leak  <- glm(fml_leak,  data = train, family = binomial)
m_clean <- glm(fml_clean, data = train, family = binomial)

auc <- function(p, y) {           # probability a random winner scores above a random loser
  r <- rank(p); n1 <- sum(y == 1); n0 <- sum(y == 0)
  (sum(r[y == 1]) - n1 * (n1 + 1) / 2) / (n1 * n0)
}
top_decile <- function(p, y) mean(y[p >= quantile(p, 0.9)])

# evaluated on later leads, with meetings as recorded at the end of the cycle (the leak)
p_leak_hist <- predict(m_leak, test, type = "response")
# scored when the lead arrives: no meetings have happened yet
test_new <- test; test_new$meetings <- 0
p_leak_new <- predict(m_leak, test_new, type = "response")
p_clean <- predict(m_clean, test, type = "response")

acc <- function(p, y) mean((p >= 0.5) == (y == 1))
res <- data.frame(
  model = c("with meetings, judged on finished records", "with meetings, used on arriving leads",
            "without meetings", "true probabilities"),
  auc = round(c(auc(p_leak_hist, test$won), auc(p_leak_new, test$won), auc(p_clean, test$won),
                auc(test$p_true, test$won)), 3),
  accuracy_pct = round(100 * c(acc(p_leak_hist, test$won), acc(p_leak_new, test$won),
                               acc(p_clean, test$won), acc(test$p_true, test$won)), 1),
  mean_score_pct = round(100 * c(mean(p_leak_hist), mean(p_leak_new), mean(p_clean), mean(test$p_true)), 1),
  top_decile_win_pct = round(100 * c(top_decile(p_leak_hist, test$won), top_decile(p_leak_new, test$won),
                                     top_decile(p_clean, test$won), top_decile(test$p_true, test$won)), 1))
cat(sprintf("Overall win rate among later leads: %.1f%%\n", 100 * mean(test$won)))
cat(sprintf("Expected wins from 1,000 arriving leads: leaked model %.0f, clean model %.0f, truth %.0f\n", 1000 * mean(p_leak_new), 1000 * mean(p_clean), 1000 * mean(test$p_true)))
print(res, row.names = FALSE)

cat("\nCoefficients without meetings (true values: 0.35, 0.9, 0.12, 0.45)\n")
print(round(coef(m_clean)[c("log(employees)", "fit_industry", "web_visits", "contacts")], 3))

# account level: several contacts from one account are one buying center, not several leads
cat(sprintf("\nLeads with more than one contact from the same account: %.0f%%\n", 100 * mean(leads$contacts > 1)))
saveRDS(list(res = res, clean = coef(m_clean), leak = coef(m_leak)), "data/lead_results.rds")
