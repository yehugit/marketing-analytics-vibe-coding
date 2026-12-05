# Chapter 3: estimate the carryover rate and the effect of ad stock on sales


mossgrove <- read.csv("data/mossgrove_weekly.csv")

# Ad stock for a given carryover rate: this week's spending plus
# lambda times last week's ad stock
adstock <- function(spend, lambda) {
  stock <- numeric(length(spend))
  stock[1] <- spend[1]
  for (t in 2:length(spend)) stock[t] <- spend[t] + lambda * stock[t - 1]
  stock
}

# Try every carryover rate from 0 to 0.95 and keep the one whose regression
# fits best (smallest sum of squared errors)
fit_grid <- function(data, formula) {
  grid <- seq(0, 0.95, by = 0.01)
  sse <- sapply(grid, function(l) {
    data$adstock <- adstock(data$spend, l)
    sum(resid(lm(formula, data = data))^2)
  })
  best <- grid[which.min(sse)]
  data$adstock <- adstock(data$spend, best)
  list(lambda = best, model = lm(formula, data = data), grid = grid, sse = sse)
}

correct <- fit_grid(mossgrove, sales ~ adstock + holiday)
naive   <- fit_grid(mossgrove, sales ~ adstock)

report <- function(fit, margin = 0.35) {
  b <- coef(fit$model)["adstock"]
  per_dollar <- b / (1 - fit$lambda)          # long-run sales per ad dollar
  roi <- per_dollar * margin - 1
  c(lambda = fit$lambda, beta = unname(b),
    sales_per_dollar = unname(per_dollar), roi = unname(roi))
}

cat("Model with holiday season:\n");    print(round(summary(correct$model)$coefficients, 3))
cat("\nModel without holiday season:\n"); print(round(summary(naive$model)$coefficients, 3))
cat("\n")
print(round(rbind(with_holiday = report(correct), without_holiday = report(naive)), 3))

# Figure: fit (sum of squared errors) across carryover rates, with-holiday model
png("figures/fig3_sse_by_lambda.png", width = 1800, height = 1000, res = 300)
par(mar = c(4, 4.5, 1, 1))
plot(correct$grid, correct$sse / 1e9, type = "l", lwd = 2,
     xlab = "Carryover rate (lambda)", ylab = "Sum of squared errors (billions)")
abline(v = correct$lambda, lty = 2)
dev.off()

# How the omission shows itself: average residual by season, naive model
mossgrove$naive_resid <- resid(naive$model)
cat("\nAverage residual of the model without the holiday season:\n")
print(round(tapply(mossgrove$naive_resid, mossgrove$holiday, mean)))

# Business consequence of each estimate for an extra $120,000 of holiday spending
extra <- 120000
est <- rbind(with_holiday = report(correct), without_holiday = report(naive))
cat("\nProjected profit from an extra $120,000 (35% margin):\n")
print(round(extra * est[, "roi"]))
cat("True profit:", round(extra * (1.0 / (1 - 0.6) * 0.35 - 1)), "\n")
