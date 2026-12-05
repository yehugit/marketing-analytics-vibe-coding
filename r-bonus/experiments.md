# Chapter 16. Experiments and A/B Testing: Did It Work?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The tests in this chapter are among the most standardized in statistics, so a translation into R should be routine. It is routine to write. Whether it gives the same answer depends on defaults that neither language prints.

> **Prompt**
>
> Translate the store promotion test, the sample size calculation, the coupon test, the checkout results on days 6 and 28, the sample ratio check, and the test of differing cell effects into R. Use each test's standard function with its default settings, and for the t-test and the proportion test also show the other common setting.

The assistant's translation runs each test with R's standard function and its default settings:

```r
suppressMessages(library(dplyr))

# Store promotion test: difference in store-level changes
st <- read.csv("data/store_promotion.csv")
st$change <- st$units_during - st$units_before
tw <- t.test(st$change[st$promo == 1], st$change[st$promo == 0])
ts <- t.test(st$change[st$promo == 1], st$change[st$promo == 0], var.equal = TRUE)
cat(sprintf("Store lift: %.2f\n", mean(st$change[st$promo == 1]) - mean(st$change[st$promo == 0])))
cat(sprintf("R default (Welch): t = %.3f, df = %.1f, p = %.2e, 95%% CI %.2f to %.2f\n",
            tw$statistic, tw$parameter, tw$p.value, tw$conf.int[1], tw$conf.int[2]))
cat(sprintf("var.equal = TRUE:  t = %.3f, df = %.0f, p = %.2e, 95%% CI %.2f to %.2f\n",
            ts$statistic, ts$parameter, ts$p.value, ts$conf.int[1], ts$conf.int[2]))

# Power: required visitors per group for 3.2% -> 3.52%
cat(sprintf("Per group for 3.2%% -> 3.52%%: %.0f visitors\n",
            power.prop.test(p1 = 0.032, p2 = 0.0352, power = 0.80)$n))

# Coupon test: two-proportion test
cp <- read.csv("data/coupon_test.csv")
ov <- cp %>% group_by(coupon) %>% summarise(customers = n(), buyers = sum(bought))
po <- prop.test(ov$buyers[2:1], ov$customers[2:1])
pn <- prop.test(ov$buyers[2:1], ov$customers[2:1], correct = FALSE)
cat(sprintf("Coupon: p = %.2e, 95%% CI %.2f to %.2f points; without correction p = %.2e, CI %.2f to %.2f\n",
            po$p.value, 100 * po$conf.int[1], 100 * po$conf.int[2],
            pn$p.value, 100 * pn$conf.int[1], 100 * pn$conf.int[2]))

# Checkout test on day 6 and day 28
ck <- read.csv("data/checkout_test.csv")
for (d in c(6, 28)) {
  x <- c(sum(ck$orders_b[1:d]), sum(ck$orders_a[1:d]))
  n <- c(sum(ck$visitors_b[1:d]), sum(ck$visitors_a[1:d]))
  cat(sprintf("Checkout day %d: p = %.4f; without correction p = %.4f\n", d,
              prop.test(x, n)$p.value, prop.test(x, n, correct = FALSE)$p.value))
}

# Sample ratio check on the product page test
pp <- read.csv("data/product_page_test.csv")
cat(sprintf("Sample ratio check: p = %.2e\n", chisq.test(table(pp$group), p = c(0.5, 0.5))$p.value))

# Do the coupon's effects differ across the 20 cells? (logistic regression)
cp$cell <- paste(cp$region, cp$age_group)
m0 <- glm(bought ~ coupon + cell, family = binomial, data = cp)
m1 <- glm(bought ~ coupon * cell, family = binomial, data = cp)
lr <- anova(m0, m1, test = "LRT")
cat(sprintf("Cells: LR chi-square = %.1f on %d df, p = %.3f\n",
            lr$Deviance[2], lr$Df[2], lr$`Pr(>Chi)`[2]))
```

The translation, saved as translate_ch16.R in the chapter's folder, prints:

```text
Store lift: 17.29
R default (Welch): t = 7.188, df = 51.6, p = 2.58e-09, 95% CI 12.46 to 22.11
var.equal = TRUE:  t = 8.502, df = 118, p = 6.68e-14, 95% CI 13.26 to 21.31
Per group for 3.2% -> 3.52%: 49776 visitors
Coupon: p = 5.73e-07, 95% CI 1.17 to 2.68 points; without correction p = 5.35e-07, CI 1.17 to 2.67
Checkout day 6: p = 0.0224; without correction p = 0.0209
Checkout day 28: p = 0.4751; without correction p = 0.4677
Sample ratio check: p = 3.55e-149
Cells: LR chi-square = 18.0 on 19 df, p = 0.523
```

Running the Python and R versions side by side (Python 3.13 with scipy 1.18 and statsmodels 0.15; R 4.3) gives Table 16.3.

**Table 1****6****.****3****.** Experiment results from the chapter's Python code and from R with its default settings, compared with the truth.

| Quantity | Python, as in the chapter | R default | True value |
|---|---|---|---|
| Store lift, units per day | 17.29 | 17.29 | 18.00 |
| Store test p-value | 2.6e-09 | 2.6e-09 | (lift is real) |
| Store test 95% interval | 12.46 to 22.11 | 12.46 to 22.11 | contains 18 |
| Coupon lift, points | 1.92 | 1.92 | 1.50 |
| Coupon test p-value | 5.4e-07 | 5.7e-07 | (lift is real) |
| Checkout day 6 p-value | 0.0209 | 0.0224 | (no effect) |
| Sample ratio p-value | 3.6e-149 | 3.6e-149 | (logging failure) |
| Cell interaction test p-value | 0.523 | 0.523 | (no difference) |

The estimates agree exactly, as they must, since a difference in averages has only one definition. The tests agree only where the two languages' defaults happen to match.

The store test agrees to every digit, but only because the chapter's Python code asked for Welch's test by name. R's `t.test()` runs Welch's test unless told otherwise; scipy's `ttest_ind()` assumes the two groups have equal variances unless given `equal_var=False`. Had the assistant's Python code kept scipy's default, the translation would not have matched. With the promotion stores' changes far more variable than the control stores', the equal-variance test pools the two spreads, understates the uncertainty in the smaller and noisier promotion group, and reports a p-value about forty thousand times smaller (6.7e-14) and a narrower interval (13.26 to 21.31). R gives that answer too when told `var.equal = TRUE`, as the third line of its output shows. Here both intervals contain the true lift, so no decision changes. But the narrower interval sits closer to the break-even lift of 15.31 than it should, and a test with smaller groups or a larger gap in spreads could move a promotion from "uncertain" to "clearly pays" on the strength of a default. For experiments, Welch's test is the safer choice, because the treatment itself often changes the spread of the outcome, as it did here.

The proportion tests differ by a small amount for a different reason. R's `prop.test()` applies a **continuity correction**, a small adjustment that makes the test slightly more conservative; statsmodels' `proportions_ztest()`, used throughout the chapter, does not. The corrected p-value is always a little larger. In the coupon test the difference is immaterial. On day 6 of the checkout test it moves the p-value from 0.0209 to 0.0224, and on day 28 from 0.468 to 0.475; a test sitting near 0.05 could cross the line in one language and not the other. Adding `correct = FALSE` in R reproduces the Python p-values exactly. Neither version is wrong; they are different tests. What matters is knowing which one produced a number, and never comparing p-values across tools without checking. The peeking simulation earlier in this chapter used the uncorrected test; with the correction, its false-winner rates would be slightly lower, but the pattern would be the same.

The sample ratio check agrees to every digit. scipy's `chisquare()` and R's `chisq.test()` compute the same statistic, and neither has a hidden setting that matters for a two-group count.

Two more gaps have nothing to do with test defaults. The sample size calculation gives 49,750 visitors per group in Python and 49,776 in R, because the two use slightly different approximations to the same power formula; both describe the same two-week test. The simulations differ more, because R and Python generate different random numbers even from the same seed. An earlier R version of this chapter's peeking simulation declared false winners in 28.7 percent of no-effect tests under daily looks, against 26.4 percent here, and its always-valid p-value found the 0.2-point lift in 43.9 percent of tests, against 42.2 percent here. Both versions are honest draws from the same experiment, and they differ by about what 2,000 or 4,000 simulated tests allow. The logistic regression that tests whether the coupon's effect differs across cells involves neither random numbers nor competing defaults, and it agrees to every printed digit.

None of the gaps is a bug. Each library documents its choice. The habit that catches them is the one this book recommends throughout: before trusting a translation, rerun a case whose answer is known, here the Python results, and explain any difference before moving on.
