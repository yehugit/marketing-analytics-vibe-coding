# Chapter 12: the same analyses in R (translation of python/ch12_main.py).
# Run from the chapter folder (pricing): Rscript r_translation/ch12_translation.R
# Needs the AER package (ivreg; it loads sandwich for vcovHC).
suppressMessages(library(AER))
pints <- read.csv("data/cobbleford_weekly.csv")
ll <- lm(log(units) ~ log(price) + temp_f, data = pints)
iv <- ivreg(log(units) ~ log(price) + temp_f | log(unit_cost) + temp_f, data = pints)
se <- sqrt(diag(vcovHC(iv, type = "HC1")))    # errors whose spread may differ across weeks
e <- coef(iv)["log(price)"]; c_bar <- mean(pints$unit_cost)
cat("Log-log elasticity:", round(coef(ll)["log(price)"], 4), "\n")
cat("Instrumental variables elasticity:", round(e, 4), " HC1 standard error:", round(se["log(price)"], 4), "\n")
cat("Best pint price:", round(c_bar * e / (e + 1), 3), "\n")

test <- read.csv("data/maker_price_test.csv")
k <- coef(lm(units ~ price + I(price >= 100), data = test))
maker_profit <- function(p, pod = 0) (p - 75 + pod) * max(k[1] + k[2] * p + k[3] * (p >= 100), 0)
bfgs <- function(s) optim(s, function(p) -maker_profit(p), method = "BFGS")$par
cat("BFGS from 90:", round(bfgs(90), 2), "\n")
ends <- sapply(seq(75, 155, by = 10), bfgs)
cat("Starts (of 9) ending at 117.71:", sum(round(ends, 2) == 117.71), "\n")
cat("Bounded search 60-160:", round(optimize(maker_profit, c(60, 160), maximum = TRUE)$maximum, 3), "\n")
cat("Tie-in price:", round(optimize(maker_profit, c(40, 160), maximum = TRUE, pod = 120)$maximum, 2), "\n")

hist <- read.csv("data/harrowgate_nights.csv")
negll <- function(par) {
  open <- !hist$sold_out
  -(sum(dnorm(hist$full_sold[open], par[1], exp(par[2]), log = TRUE)) +
    sum(pnorm(hist$full_sold[!open], par[1], exp(par[2]), lower.tail = FALSE, log.p = TRUE)))
}
est <- optim(c(mean(hist$full_sold), log(sd(hist$full_sold))), negll)
protect <- function(mu, s) qnorm(1 - 95 / 210, mu, s)
y_naive <- protect(mean(hist$full_sold), sd(hist$full_sold))
y_cens <- protect(est$par[1], exp(est$par[2]))
cat("Censored mean and sd:", round(est$par[1], 1), round(exp(est$par[2]), 1), "\n")
set.seed(1299)
fd <- pmax(0, round(rnorm(20000, 55, 12))); dd <- pmax(0, round(rnorm(20000, 110, 15)))
revenue <- function(y) { ds <- pmin(dd, 120 - round(y)); mean(95 * ds + 210 * pmin(fd, 120 - ds)) }
cat("Yearly gap, bookings vs censored:", round(365 * (revenue(y_cens) - revenue(y_naive))), "\n")

# candle shop: always the best guess, 1,000 runs of 104 weeks
a <- 500; b <- 12; cost <- 10
guess <- function(p, q) {
  bh <- if (var(p) > 0) -cov(p, q) / var(p) else NA
  est <- if (is.finite(bh) && bh > 0) ((mean(q) + bh * mean(p)) / bh + cost) / 2 else 30
  min(max(est, 15), 40)
}
run <- function(seed) {
  set.seed(seed); p <- c(30, 31); q <- a - b * p + rnorm(2, 0, 40)
  for (t in 3:104) { pt <- guess(p, q); p <- c(p, pt); q <- c(q, a - b * pt + rnorm(1, 0, 40)) }
  guess(p, q)
}
final <- sapply(5001:6000, run)
cat("Always the best guess, final guess off by > $2:", round(100 * mean(abs(final - (a / b + cost) / 2) > 2)), "percent of runs\n")
