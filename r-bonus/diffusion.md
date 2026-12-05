# Chapter 11. New Product Diffusion: How Will It Spread?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The Bass fit is the analysis most likely to be translated, because many forecasting and statistics teams work in R. The request was short.

> **Prompt** Translate the Bass model fit in ch11_main.py into R, and fit it to the first 18 months and to all 48 months.

A faithful translation uses R's nls() with the same formula, the same starting values, and the same bounds:

```r
sales <- read.csv("data/copperline_monthly.csv")
bass_F <- function(t, p, q) (1 - exp(-(p + q) * t)) / (1 + (q / p) * exp(-(p + q) * t))
bass_n <- function(t, m, p, q) m * (bass_F(t, p, q) - bass_F(t - 1, p, q))

for (n in c(18, 48)) {
  d <- sales[sales$month <= n, ]
  fit <- nls(adopters ~ bass_n(month, m, p, q), data = d,
             start = list(m = 2 * max(d$cumulative), p = 0.01, q = 0.2),
             algorithm = "port", lower = c(m = max(d$cumulative), p = 1e-6, q = 1e-6),
             upper = c(m = 1e7, p = 1, q = 3))
  est <- coef(fit)
  cat(sprintf("%d months: m = %.0f, p = %.4f, q = %.3f, peak month %.1f\n", n,
              est["m"], est["p"], est["q"], log(est["q"] / est["p"]) / (est["p"] + est["q"])))
}
```

Running it prints:

```text
18 months: m = 173712, p = 0.0041, q = 0.181, peak month 20.5
48 months: m = 181663, p = 0.0036, q = 0.186, peak month 20.7
```

The translation an assistant writes when the request does not mention starting values is shorter: nls(adopters ~ bass_n(month, m, p, q), data = d). Table 11.3 compares both with the Python fits and the truth. The full scripts are in the diffusion folder on GitHub.

Without starting values, the Python fit gives:

```python
for n in [18, 48]:          # no starting values: curve_fit starts every parameter at 1
    d = sales[sales.month <= n]
    try:
        with np.errstate(over="ignore"):    # the absurd start overflows; silence those warnings
            e, _ = curve_fit(bass_n, d.month, d.adopters)
        print(f"{n} months: m = {e[0]:.0f}, p = {e[1]:.4f}, q = {e[2]:.3f}, "
              f"peak month {np.log(e[2] / e[1]) / (e[1] + e[2]):.1f}")
    except RuntimeError as err:
        print(f"{n} months: failed: {err}")
```

```text
18 months: failed: Optimal parameters not found: Number of calls to function has reached maxfev = 800.
48 months: m = 181663, p = 0.0036, q = 0.186, peak month 20.7
```

The R fit without starting values gives:

```r
options(useFancyQuotes = FALSE)   # plain quotes in messages
for (n in c(18, 48)) {   # nls with no starting values
  d <- sales[sales$month <= n, ]
  r <- withCallingHandlers(
    tryCatch(nls(adopters ~ bass_n(month, m, p, q), data = d),
             error = function(e) paste("Error:", conditionMessage(e))),
    warning = function(w) { cat("Warning:", conditionMessage(w), "\n"); invokeRestart("muffleWarning") })
  cat(n, "months:", if (is.character(r)) r else round(coef(r), 4), "\n")
}
```

```text
Warning: No starting values specified for some parameters.
Initializing 'm', 'p' to '1.'.
Consider specifying 'start' or using a selfStart model
18 months: Error: non-numeric argument to binary operator
Warning: No starting values specified for some parameters.
Initializing 'm', 'p' to '1.'.
Consider specifying 'start' or using a selfStart model
48 months: Error: non-numeric argument to binary operator
```

Table 11.3. Bass estimates in Python and R (truth: m = 180,000, p = 0.004, q = 0.18, peak month 20.7)

| Method | Months | Market potential | p | q | Peak month |
|---|---|---|---|---|---|
| Python curve_fit with starting values | 18 | 173,713 | 0.0041 | 0.181 | 20.5 |
| R nls with the same starting values | 18 | 173,712 | 0.0041 | 0.181 | 20.5 |
| Python curve_fit, no starting values | 18 | failed |  |  |  |
| Python curve_fit with starting values | 48 | 181,663 | 0.0036 | 0.186 | 20.7 |
| R nls with the same starting values | 48 | 181,663 | 0.0036 | 0.186 | 20.7 |
| Python curve_fit, no starting values | 48 | 181,663 | 0.0036 | 0.186 | 20.7 |
| R nls, no starting values | either | error |  |  |  |

With the same starting values and bounds, the two languages agree to within one household: 173,713 in Python against 173,712 in R at 18 months, and 181,663 in both at 48. The two fitting routines use different algorithms and stop at slightly different points on a nearly flat surface; the nine-month fit shows the same one-household gap at the top of its interval (91,248 against 91,247). They part ways where the data say little. With 12 months, R stops with a convergence error, while Python runs to the upper bound of 10 million households without a warning, as Table 11.1 shows. The 300 simulated launches and the seeding campaign depend on random draws that the two languages generate differently, so their R versions give slightly different summaries. In R, where a fit counts as failed only when it stops with an error, 39 percent of the nine-month fits failed and the median estimate was 37 percent of the truth; random, hub, and bridge seeds added 80, 192, and 187 incremental adopters. The Stridewell logit models use the same person-week file in both languages, and their estimates match to the third decimal.

The gap is in what each language does when no starting values are given. Python's curve_fit silently starts every parameter at 1, which for the Bass model means a market potential of one household and a coefficient of innovation of 100 percent a month. With 48 months of data, the optimizer happened to climb from that absurd start to the right answer. With 18 months, it gave up after 800 attempts with "Optimal parameters not found." An analyst who tested the code only on the full history would conclude that it works and then watch it fail on the next launch, exactly when a forecast is most needed. R's nls() warns, "Consider specifying 'start' or using a selfStart model," sets m and p to 1, and then stops with an error at both lengths. It does not set q at all, because q is also the name of R's built-in function for quitting, so nls does not recognize it as a parameter to estimate. The message is cryptic, but at least the analysis stops. Nonlinear models need starting values chosen from the data, and code in either language should be tested on the short histories it will face in practice.
