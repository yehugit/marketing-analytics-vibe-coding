# Chapter 8: estimating Cobbleford's pint demand. Run from the ch08 folder.
suppressMessages(library(dplyr))
pints <- read.csv("data/cobbleford_weekly.csv")

cat("== Data ==\n")
cat("Weeks:", nrow(pints), " Price range:", range(pints$price), " Mean price:", round(mean(pints$price), 2), "\n")
cat("Mean unit cost:", round(mean(pints$unit_cost), 2), " Mean units:", round(mean(pints$units)), "\n")
print(summary(pints[, c("temp_f", "unit_cost", "price", "units")]))

cat("\n== The opening analysis: log units on log price ==\n")
naive <- lm(log(units) ~ log(price), data = pints)
print(round(summary(naive)$coefficients, 3))
cat("R-squared:", round(summary(naive)$r.squared, 3), "\n")

cat("\n== Planted error: semi-log model read as an elasticity ==\n")
semi <- lm(log(units) ~ price + temp_f, data = pints)
print(round(summary(semi)$coefficients, 4))
cat("Coefficient times mean price:", round(coef(semi)["price"] * mean(pints$price), 2), "\n")

cat("\n== Log-log with temperature ==\n")
ll <- lm(log(units) ~ log(price) + temp_f, data = pints)
print(round(summary(ll)$coefficients, 4))

cat("\n== Do prices move with demand? ==\n")
cat("Correlation of price with temperature:", round(cor(pints$price, pints$temp_f), 2), "\n")
pints$season <- ifelse(pints$temp_f >= 70, "warm (70F+)", ifelse(pints$temp_f < 45, "cold (<45F)", "mild"))
print(pints %>% group_by(season) %>% summarise(weeks = n(), avg_price = round(mean(price), 2),
                                           avg_units = round(mean(units)), .groups = "drop"))

cat("\n== Using only cost-driven price changes (two steps) ==\n")
step1 <- lm(log(price) ~ log(unit_cost) + temp_f, data = pints)
print(round(summary(step1)$coefficients, 4))
cat("Step 1 R-squared:", round(summary(step1)$r.squared, 3), "\n")
pints$log_price_from_cost <- fitted(step1)
step2 <- lm(log(units) ~ log_price_from_cost + temp_f, data = pints)
cat("Step 2 (estimates only)\n")
print(round(coef(step2), 4))   # the second stage's printed standard errors are not valid for IV

cat("\n== The same model in one step, with valid standard errors ==\n")
suppressMessages({library(AER); library(sandwich); library(lmtest)})
iv <- ivreg(log(units) ~ log(price) + temp_f | log(unit_cost) + temp_f, data = pints)
robust <- vcovHC(iv, type = "HC1")                  # error spread may differ across weeks
print(round(coeftest(iv, vcov = robust)[, ], 4))
ci <- coef(iv)["log(price)"] + c(-1.96, 1.96) * sqrt(robust["log(price)", "log(price)"])
cat("95% interval for the elasticity:", round(ci, 2), "\n")
cat("Week-to-week correlation of residuals:", round(acf(resid(iv), plot = FALSE)$acf[2], 2), "\n")
cat("For comparison, second-stage OLS standard error (invalid):",
    round(summary(step2)$coefficients["log_price_from_cost", "Std. Error"], 4),
    "; Newey-West (lag 4):", round(sqrt(NeweyWest(iv, lag = 4, prewhite = FALSE)[2, 2]), 4), "\n")

# ---- what each estimate recommends, and what it would earn ----
# True demand from the simulation (stated in the text): elasticity -2.5, temperature 0.025
e_true <- -2.5; A <- log(4200) - e_true * log(5.5); temp_eff <- 0.025
c_bar <- mean(pints$unit_cost); t_bar <- mean(pints$temp_f)
true_units <- function(p) exp(A + e_true * log(p) + temp_eff * (t_bar - 57))
true_profit <- function(p) (p - c_bar) * true_units(p)
opt_price <- function(e) if (e < -1) c_bar * e / (e + 1) else NA
est <- c(naive = unname(coef(naive)[2]), with_temperature = unname(coef(ll)[2]),
         cost_driven = unname(coef(step2)[2]), true = e_true)
tab <- data.frame(estimate = names(est), elasticity = round(est, 2),
                  recommended_price = round(sapply(est, opt_price), 2))
tab$true_weekly_profit <- round(ifelse(is.na(tab$recommended_price), NA, true_profit(tab$recommended_price)))
cat("\n== Recommended prices and true weekly profit (average week, mean cost", round(c_bar, 2), ") ==\n")
print(tab, row.names = FALSE)
cat("Current average price", round(mean(pints$price), 2), "earns", round(true_profit(mean(pints$price))), "\n")
p_up <- 1.20 * mean(pints$price)
cat("Opening case: 20% increase to", round(p_up, 2), "earns", round(true_profit(p_up)),
    "; units change", round(100 * (true_units(p_up) / true_units(mean(pints$price)) - 1), 1), "%\n")
naive_units_change <- 100 * (1.2^coef(naive)[2] - 1)
cat("Naive model predicted units change", round(naive_units_change, 1), "% and revenue change",
    round(100 * (1.2 * 1.2^coef(naive)[2] - 1), 1), "%\n")
saveRDS(list(tab = tab, c_bar = c_bar, t_bar = t_bar), "data/demand_results.rds")
