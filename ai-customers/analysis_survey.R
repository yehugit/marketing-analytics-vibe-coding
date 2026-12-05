# Chapter 20: synthetic survey versus human benchmark. Run from this folder.
suppressMessages(library(dplyr))
hs  <- read.csv("data/human_survey.csv")
ss  <- read.csv("data/synthetic_survey.csv")
ssb <- read.csv("data/synthetic_survey_20000.csv")
pilot <- read.csv("data/human_pilot.csv")
pop <- read.csv("data/population_truth.csv")   # truth, for checking only
cost <- 1.80

se <- function(x) sd(x) / sqrt(length(x))
cat("---- Means and standard errors ----\n")
summ <- data.frame(
  source = c("Synthetic, 2,000 personas", "Synthetic, 20,000 personas", "Human survey, 1,200", "Truth (population)"),
  mean = c(mean(ss$wtp_answer), mean(ssb$wtp_answer), mean(hs$wtp_answer), mean(pop$wtp)),
  sd = c(sd(ss$wtp_answer), sd(ssb$wtp_answer), sd(hs$wtp_answer), sd(pop$wtp)),
  se = c(se(ss$wtp_answer), se(ssb$wtp_answer), se(hs$wtp_answer), NA))
print(summ, digits = 3, row.names = FALSE)

# ---- Demand curves and the price each source recommends ----
grid <- seq(2.49, 6.49, by = 0.25)
share_at <- function(w, p) mean(w >= p)
curve <- data.frame(price = grid,
  synthetic = sapply(grid, function(p) share_at(ss$wtp_answer, p)),
  human = sapply(grid, function(p) share_at(hs$wtp_answer, p)),
  truth = sapply(grid, function(p) share_at(pop$wtp, p)))
best <- function(sh) grid[which.max((grid - cost) * sh)]
p_syn <- best(curve$synthetic); p_hum <- best(curve$human); p_true <- best(curve$truth)
true_profit <- function(p) 1000 * (p - cost) * share_at(pop$wtp, p)
cat("\n---- Price recommended by each source (cost $1.80) ----\n")
rec <- data.frame(source = c("Synthetic survey", "Human survey", "Truth"),
  price = c(p_syn, p_hum, p_true),
  predicted_buy_share = c(share_at(ss$wtp_answer, p_syn), share_at(hs$wtp_answer, p_hum), share_at(pop$wtp, p_true)),
  true_buy_share = c(share_at(pop$wtp, p_syn), share_at(pop$wtp, p_hum), share_at(pop$wtp, p_true)),
  true_profit_per_1000 = c(true_profit(p_syn), true_profit(p_hum), true_profit(p_true)))
print(rec, digits = 3, row.names = FALSE)
saveRDS(curve, "data/demand_curves.rds")

# ---- Subgroup gaps (stereotyping) ----
gap <- function(d, v) mean(d[[v]][d$age == "18-34"]) - mean(d[[v]][d$age == "55+"])
cat("\n---- Gap in mean WTP, ages 18-34 minus 55+ ----\n")
gaps <- data.frame(source = c("Synthetic", "Human survey", "Truth"),
  gap = c(gap(ss, "wtp_answer"), gap(hs, "wtp_answer"), gap(pop, "wtp")))
print(gaps, digits = 3, row.names = FALSE)
cat("\nMean WTP by age group:\n")
by_age <- bind_rows(
  ss %>% group_by(age) %>% summarise(m = mean(wtp_answer)) %>% mutate(source = "Synthetic"),
  hs %>% group_by(age) %>% summarise(m = mean(wtp_answer)) %>% mutate(source = "Human survey"),
  pop %>% group_by(age) %>% summarise(m = mean(wtp)) %>% mutate(source = "Truth"))
print(as.data.frame(tidyr::pivot_wider(by_age, names_from = age, values_from = m)), digits = 3)

# ---- Order effects ----
ssr <- read.csv("data/synthetic_survey_reversed.csv")
hsr <- read.csv("data/human_survey_reversed.csv")
cat("\n---- Order effect: high-to-low listing minus low-to-high ----\n")
cat(sprintf("Synthetic: %.2f   Human: %.2f\n",
            mean(ssr$wtp_answer) - mean(ss$wtp_answer), mean(hsr$wtp_answer) - mean(hs$wtp_answer)))

# ---- Validation against a small human pilot ----
cells <- function(d) d %>% group_by(age, income) %>% summarise(m = mean(wtp_answer), n = n(), .groups = "drop")
cmp <- inner_join(cells(ss), cells(pilot), by = c("age", "income"), suffix = c("_syn", "_pilot"))
cat("\n---- Synthetic versus pilot, nine age-by-income cells ----\n")
cat(sprintf("Correlation of cell means: %.2f\n", cor(cmp$m_syn, cmp$m_pilot)))
cat(sprintf("Mean difference (synthetic - pilot): %.2f\n", mean(ss$wtp_answer) - mean(pilot$wtp_answer)))
cat(sprintf("Ratio of person-level sd (pilot / synthetic): %.2f\n", sd(pilot$wtp_answer) / sd(ss$wtp_answer)))
fit <- lm(m_pilot ~ m_syn, data = cmp, weights = n_pilot)
cat(sprintf("Calibration slope %.2f, intercept %.2f\n", coef(fit)[2], coef(fit)[1]))

# Calibrated synthetic distribution: map each persona's cell mean through the calibration
# line, then add person-level spread at the pilot's residual sd.
set.seed(20)
cellmean <- ss %>% group_by(age, income) %>% mutate(cm = mean(wtp_answer)) %>% pull(cm)
resid_sd <- sqrt(max(var(pilot$wtp_answer) - var(predict(fit, newdata = data.frame(m_syn = cellmean))), 0))
cal <- predict(fit, newdata = data.frame(m_syn = cellmean)) + rnorm(nrow(ss), 0, resid_sd)
p_cal <- best(sapply(grid, function(p) share_at(cal, p)))
p_pilot <- best(sapply(grid, function(p) share_at(pilot$wtp_answer, p)))
cat("\n---- Prices after validation ----\n")
print(data.frame(source = c("Synthetic, uncalibrated", "Synthetic, calibrated to pilot", "Pilot alone (n = 200)", "Human survey (n = 1,200)", "Truth"),
  price = c(p_syn, p_cal, p_pilot, p_hum, p_true),
  true_profit_per_1000 = sapply(c(p_syn, p_cal, p_pilot, p_hum, p_true), true_profit)), digits = 4, row.names = FALSE)
cat(sprintf("Calibrated gap 18-34 minus 55+: %.2f\n",
            mean(cal[ss$age == "18-34"]) - mean(cal[ss$age == "55+"])))

# ---- Validation on published versus new studies ----
v <- read.csv("data/validation_studies.csv")
cat("\n---- Agreement between synthetic and human effects ----\n")
for (t in c("published", "novel")) {
  d <- v[v$type == t, ]
  cat(sprintf("%-9s correlation %.2f, mean absolute error %.2f\n", t, cor(d$synthetic_effect, d$human_effect),
              mean(abs(d$synthetic_effect - d$human_effect))))
}
