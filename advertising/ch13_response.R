# Chapter 13: advertising response curves and budget setting (ADBUDG form)
# Run from this folder. Mossgrove Coffee is fictional; all data are simulated.
set.seed(1301)
dir.create("data", showWarnings = FALSE); dir.create("figures", showWarnings = FALSE)

# True response: monthly sales lift (thousand $) in a market at spend x (thousand $)
true_a <- 90; true_c <- 2.2; true_d <- 14      # ceiling, shape, half-saturation spend
r_true <- function(x) true_a * x^true_c / (true_d^true_c + x^true_c)
margin <- 0.35

# Regional test: 48 markets, each assigned at random to a spend level for one month
levels <- seq(0, 40, by = 4)
mk <- data.frame(market = sprintf("M%02d", 1:48),
                 spend = sample(rep(levels, length.out = 48)))
mk$lift <- round(r_true(mk$spend) + rnorm(48, 0, 6), 1)
write.csv(mk, "data/response_test.csv", row.names = FALSE)

# Straight line
lin <- lm(lift ~ spend, data = mk)
cat("Linear fit: sales lift per $1 of spend =", round(coef(lin)[2], 3),
    "; profit per $1 =", round(margin * coef(lin)[2] - 1, 3), "\n")

# S-shaped curve fitted by nonlinear least squares
fit <- nls(lift ~ a * spend^c / (d^c + spend^c), data = mk,
           start = list(a = 80, c = 2, d = 15))
est <- coef(fit)
print(round(cbind(estimate = est, truth = c(true_a, true_c, true_d)), 2))

r_hat <- function(x) est["a"] * x^est["c"] / (est["d"]^est["c"] + x^est["c"])
grid <- seq(0, 40, by = 0.1)
prof_true <- margin * r_true(grid) - grid
prof_hat  <- margin * r_hat(grid) - grid
best_hat  <- grid[which.max(prof_hat)]
best_true <- grid[which.max(prof_true)]
cat(sprintf("Best spend per market-month: estimated %.1f, true %.1f (thousand $)\n", best_hat, best_true))
cat(sprintf("True monthly profit per market at: 0 -> %.2f, estimated best -> %.2f, true best -> %.2f, 40 -> %.2f\n",
            0, margin * r_true(best_hat) - best_hat, max(prof_true), margin * r_true(40) - 40))
cat(sprintf("Average return per $1 at 40: %.2f of sales; marginal return at 40: %.2f of sales\n",
            r_true(40) / 40, (r_true(40.01) - r_true(40)) / 0.01))

# Little's decision calculus: calibrate the curve from managerial judgments
# Judgments: lift with no spend = 0, ceiling = 90, lift at 10 = 25, lift at 20 = 60
judg <- function(p) { c <- p[1]; d <- p[2]
  f <- function(x) 90 * x^c / (d^c + x^c)
  (f(10) - 25)^2 + (f(20) - 60)^2 }
cal <- optim(c(2, 15), judg)$par
cat(sprintf("Calibrated from judgments: shape c = %.2f, half-saturation d = %.1f\n", cal[1], cal[2]))

png("figures/fig13_response.png", width = 1800, height = 1200, res = 300)
plot(mk$spend, mk$lift, pch = 1, xlab = "Spend per market-month (thousand $)",
     ylab = "Sales lift (thousand $)", las = 1)
lines(grid, r_hat(grid), lty = 1); abline(lin, lty = 2)
lines(grid, grid / margin, lty = 3)
legend("topleft", c("Fitted S-curve", "Straight line", "Break-even (sales = spend / margin)"),
       lty = c(1, 2, 3), bty = "n", cex = 0.8)
dev.off()
