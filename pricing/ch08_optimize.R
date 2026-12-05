# Chapter 8: searching for the best price; local and global optima; tie-in pricing.
# Run from the ch08 folder after ch08_demand.R.
pints <- read.csv("data/cobbleford_weekly.csv")
res <- readRDS("data/demand_results.rds")
c_bar <- res$c_bar; t_bar <- res$t_bar

# ---- pints: profit under the cost-driven estimate ----
step1 <- lm(log(price) ~ log(unit_cost) + temp_f, data = pints)
pints$log_price_from_cost <- fitted(step1)
step2 <- lm(log(units) ~ log_price_from_cost + temp_f, data = pints)
b <- coef(step2)
est_units  <- function(p) exp(b[1] + b[2] * log(p) + b[3] * t_bar)
est_profit <- function(p) (p - c_bar) * est_units(p)

cat("== Grid search, pints ==\n")
grid <- data.frame(price = seq(4, 9, by = 0.25))
grid$profit <- round(est_profit(grid$price))
print(grid[grid$price >= 4.5 & grid$price <= 6.5, ], row.names = FALSE)
cat("Best grid price:", grid$price[which.max(grid$profit)], "\n")
opt <- optimize(est_profit, interval = c(3.5, 10), maximum = TRUE)
cat("optimize():", round(opt$maximum, 3), " profit", round(opt$objective), "\n")
cat("Formula c*e/(e+1):", round(c_bar * b[2] / (b[2] + 1), 3), "\n")
cat("Profit 10% below / at / 10% above optimum:",
    round(est_profit(0.9 * opt$maximum)), round(opt$objective), round(est_profit(1.1 * opt$maximum)), "\n")

cat("\n== Cost pass-through ==\n")
for (cc in c(3.00, 3.30)) {
  p <- optimize(function(p) (p - cc) * est_units(p), c(3, 12), maximum = TRUE)$maximum
  cat("unit cost", cc, "-> best price", round(p, 2), "\n")
}

# ---- ice cream maker: price test ----
test <- read.csv("data/maker_price_test.csv")
cat("\n== Maker price test ==\n")
cat("Weeks:", nrow(test), " prices tested:", length(unique(test$price)), " range", range(test$price), "\n")
test$at_or_above_100 <- as.integer(test$price >= 100)
line_only <- lm(units ~ price, data = test)
with_step <- lm(units ~ price + at_or_above_100, data = test)
print(round(summary(line_only)$coefficients, 2))
print(round(summary(with_step)$coefficients, 2))
cat("R-squared line / with step:", round(summary(line_only)$r.squared, 3), round(summary(with_step)$r.squared, 3), "\n")
k <- coef(with_step)
maker_units <- function(p) pmax(k[1] + k[2] * p + k[3] * (p >= 100), 0)
unit_cost_maker <- 75
maker_profit <- function(p, pod = 0) (p - unit_cost_maker + pod) * maker_units(p)

cat("\n== Local and global optima (no pod profit) ==\n")
f <- function(p) -maker_profit(p)
for (start in c(90, 120)) {
  o <- optim(par = start, fn = f, method = "BFGS")
  cat("optim BFGS from", start, "->", round(o$par, 2), " profit", round(-o$value), "\n")
}
o2 <- optimize(maker_profit, interval = c(60, 160), maximum = TRUE)
cat("optimize on 60-160 ->", round(o2$maximum, 3), " profit", round(o2$objective), "\n")
g <- data.frame(price = seq(60, 160, by = 0.01)); g$profit <- maker_profit(g$price)
best <- g[which.max(g$profit), ]
cat("Fine grid -> best", best$price, " profit", round(best$profit), "\n")
starts <- seq(75, 155, by = 10)
ms <- t(sapply(starts, function(s) { o <- optim(s, f, method = "BFGS"); c(start = s, price = round(o$par, 2), profit = round(-o$value)) }))
print(ms)

cat("\n== Tie-in: counting pod profit ==\n")
pod <- 120
a_hat <- k[1]; b_hat <- -k[2]
cat("Formula (a/b + c - k)/2:", round((a_hat / b_hat + unit_cost_maker - pod) / 2, 2), "\n")
o3 <- optimize(function(p) maker_profit(p, pod), interval = c(40, 160), maximum = TRUE)
cat("optimize with pods:", round(o3$maximum, 2), " total profit", round(o3$objective), "\n")
p_alone <- best$price
cat("Price 99.99 with pods counted: units", round(maker_units(p_alone)), " total profit", round(maker_profit(p_alone, pod)), "\n")
cat("Price", round(o3$maximum, 2), ": units", round(maker_units(o3$maximum)),
    " machine margin per unit", round(o3$maximum - unit_cost_maker, 2),
    " machine profit", round((o3$maximum - unit_cost_maker) * maker_units(o3$maximum)),
    " pod profit", round(pod * maker_units(o3$maximum)), "\n")
saveRDS(list(k = k, best = best, tiein = o3$maximum), "data/optimize_results.rds")

cat("\n== Under the true maker demand (from the simulation; values stated in the text) ==\n")
true_units_m <- function(p) pmax(1400 - 7.5 * p - 180 * (p >= 100), 0)
tg <- data.frame(price = seq(60, 160, by = 0.01))
tg$p0 <- (tg$price - 75) * true_units_m(tg$price)
tg$p120 <- (tg$price - 75 + 120) * true_units_m(tg$price)
cat("True best price, no pods:", tg$price[which.max(tg$p0)], " with pods:", tg$price[which.max(tg$p120)], "\n")
