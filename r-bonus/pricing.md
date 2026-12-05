# Chapter 12. Pricing: What Should We Charge?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The chapter's most consequential analyses are the demand estimates, the search for the maker's best price, and the two simulations behind the hotel forecast and the candle shop's learning policies, so those are the ones to translate.

> **Prompt**
>
> Translate ch12_main.py into R: the log-log demand model with temperature; the one-step instrumental variables estimate, with standard errors that allow the error spread to differ across weeks; the best pint price; the maker's best price from a gradient search started at $90 and from nine starts between $75 and $155, from a bounded search, and with pod profit; the censored hotel forecast and its yearly revenue gap; and the share of always-best-guess candle runs that end more than $2 off. Use the same data files and report the same quantities.

The translation ran on the first try:

```r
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
```

Running it prints:

```text
Log-log elasticity: -1.7512
Instrumental variables elasticity: -2.4922  HC1 standard error: 0.1359
Best pint price: 5.219
BFGS from 90: 117.71
Starts (of 9) ending at 117.71: 9
Bounded search 60-160: 100
Tie-in price: 69.6
Censored mean and sd: 55.5 12.2
Yearly gap, bookings vs censored: 86113
Always the best guess, final guess off by > $2: 49 percent of runs
```

Table 12.3 compares the results with Python and with the true values.

**Table ****12****.3.** Chapter 12 results in Python and R, with the true values

| Quantity | True value | Python | R |
|---|---|---|---|
| Elasticity, log-log with temperature | -2.50 | -1.75 | -1.75 |
| Elasticity, instrumental variables in one step | -2.50 | -2.49 | -2.49 |
| Standard error of that elasticity, unequal error spread |  | 0.136 | 0.136 |
| Best pint price | $5.21 | $5.22 | $5.22 |
| Maker price, gradient search from $90 | $99.99 | $117.71 | $117.71 |
| Gradient searches from nine starts that end at $117.71 |  | 8 | 9 |
| Maker price, bounded search from $60 to $160 | $99.99 | just under $100 | just under $100 |
| Machine price with pod profit | $70.83 | $69.60 | $69.60 |
| Full-rate hotel demand, censored estimate (mean, standard deviation) | 55, 12 | 55.5, 12.2 | 55.5, 12.2 |
| Yearly revenue gap, bookings vs censored forecast |  | $90,453 | $86,113 |
| Always-best-guess candle runs more than $2 off |  | 48% | 49% |

Every row that uses no random numbers matches. The regressions and the instrumental variables estimate agree to every printed digit, and so does the standard error that allows the error spread to differ across weeks: R's correction and the Python routine's robust option, each with the same small-sample adjustment, are the same formula, and they agree to twelve decimals. The bounded search, the tie-in price, and the censored estimate of hotel demand agree as well.

The gradient searches differ in one detail. R's optim() with the BFGS method ended at $117.71 from all nine starts; the Python search did so from eight, and from $95 it landed on the peak at the cliff. The two routines choose the size of each step by different rules, so near a cliff they can jump to different sides. Neither is wrong: each finds a local optimum, which is why the grid and the plot come first. Python's default gradient method is a third case. Run from $90 with no method named, it stopped at $99.71 with the message "Desired error not necessarily achieved due to precision loss." That answer is close to the true best price, but for the wrong reason: the search was stuck, not finished, and an analyst who read only the number would never know.

The last two rows differ because they come from simulations. R and Python generate different random numbers even from the same seed, so the 20,000 simulated hotel nights and the 1,000 candle-shop runs are different samples in the two languages. The yearly gap between the two hotel forecasts is $90,453 in Python and $86,113 in R, and the best-guess policy ends more than $2 off in 48 and 49 percent of runs. The conclusions are the same; the exact figures carry a few percent of sampling noise, which is why the text rounds them. The checks that catch a real divergence are the ones this chapter has recommended throughout: check the sign and size of an elasticity against what the business knows, plot the profit curve before trusting an optimizer, and read the optimizer's status message as well as its answer.
