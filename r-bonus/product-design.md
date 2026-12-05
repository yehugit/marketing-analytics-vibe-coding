# Chapter 10. Product Design and Conjoint Analysis: What Should We Build?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The pooled conjoint model is the analysis to translate, because everything downstream, from willingness to pay to the simulator, depends on its coefficients.

> **Prompt** Translate the Python conditional logit for the Halverton choice data into R. Keep the same dummy coding and price in hundreds of dollars, and report the coefficients, the willingness to pay for the 100-mile battery, and the base-market shares. For comparison, also fit the shortcut an assistant might offer, an ordinary logistic regression with one yes-or-no outcome per row, and show which price label becomes the base when the labels are made a category.

A faithful translation writes the same likelihood and maximizes it with R's general-purpose optimizer. A tempting shortcut, which an assistant may offer when asked for "logistic regression in R," treats every row of the file as a separate yes-or-no outcome and fits it as an ordinary logistic regression. Both run without complaint. The assistant's answer fits both:

```r
# Same pooled conjoint model in R: a faithful translation and a tempting shortcut.
cbc <- read.csv("data/cbc_choices.csv")
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))      # "$1,500" becomes 1500
X <- cbind(rivetta  = cbc$brand == "Rivetta",   corwin   = cbc$brand == "Corwin",
           range70  = cbc$range == 70,          range100 = cbc$range == 100,
           middrive = cbc$motor == "Mid-drive", light    = cbc$weight == 50) * 1
X <- cbind(X, price100 = cbc$price_usd / 100)
task_id <- paste(cbc$resp, cbc$task)                         # one choice per respondent per task
neg_ll <- function(b) {
  v  <- as.vector(X %*% b)
  ev <- exp(v - ave(v, task_id, FUN = max))
  p  <- ev / ave(ev, task_id, FUN = sum)                     # normalize within each task
  -sum(log(p[cbc$chosen == 1]))
}
faithful <- optim(rep(0, ncol(X)), neg_ll, method = "BFGS", control = list(maxit = 500))$par
# Shortcut: treat each row as a separate yes/no outcome
shortcut <- coef(glm(cbc$chosen ~ X, family = binomial))[-1]
print(data.frame(term = colnames(X), faithful_optim = round(faithful, 4),
                 binary_glm = round(shortcut, 4), row.names = NULL))
wtp <- function(b) -b[4] / b[7] * 100
cat(sprintf("WTP 100 vs 40 miles: faithful $%.0f, binary shortcut $%.0f\n", wtp(faithful), wtp(shortcut)))
# Base-market shares (Commute 70, Rivetta Range 100, Corwin Basic)
mk <- rbind(c(0, 0, 1, 0, 1, 0, 15), c(1, 0, 0, 1, 0, 1, 24), c(0, 1, 0, 0, 0, 0, 9))
shares <- function(b) { v <- as.vector(mk %*% b); round(100 * exp(v) / sum(exp(v)), 1) }
cat("Base-market shares, faithful:", shares(faithful), "\n")
cat("Base-market shares, binary shortcut:", shares(shortcut), "\n")
# Text labels as a factor: which level becomes the base?
cat("Factor levels, first is the base:", levels(factor(cbc$price)), "\n")
```

```text
      term faithful_optim binary_glm
1  rivetta         0.2661     0.2392
2   corwin        -0.0424    -0.0456
3  range70         0.6291     0.5640
4 range100         1.0462     0.9429
5 middrive         0.5531     0.4830
6    light         0.4444     0.4024
7 price100        -0.1304    -0.1189
WTP 100 vs 40 miles: faithful $802, binary shortcut $793
Base-market shares, faithful: 45.6 25.1 29.3 
Base-market shares, binary shortcut: 44 25.8 30.1 
Factor levels, first is the base: $1,500 $2,400 $900 
```

**Table 10.5.** Pooled conjoint estimates in Python and R, with the true population averages

| Term | Python, scipy | R, optim | R, binary-logit shortcut | True average |
|---|---|---|---|---|
| Rivetta brand | 0.266 | 0.266 | 0.239 | 0.24 |
| Corwin brand | -0.042 | -0.042 | -0.046 | -0.02 |
| 70-mile range | 0.629 | 0.629 | 0.564 | 0.64 |
| 100-mile range | 1.046 | 1.046 | 0.943 | 1.02 |
| Mid-drive motor | 0.553 | 0.553 | 0.483 | 0.66 |
| 50-pound weight | 0.444 | 0.444 | 0.402 | 0.48 |
| Price per $100 | -0.130 | -0.130 | -0.119 | -0.148 |
| Willingness to pay, 100-mile range | $802 | $802 | $793 | $689 |
| Base-market share, Commute 70 | 45.6% | 45.6% | 44.0% | 42.8% |

The faithful translation matches Python to every digit shown; at full precision the two optimizers stop within 0.00001 of each other. The shortcut does not. It ignores that each task is one choice among three bikes and treats each bike as an independent coin flip. Its coefficients are about 10 percent smaller across the board. Because the shrinkage is roughly proportional, ratios such as willingness to pay survive almost intact ($793 against $802). Anything that depends on the size of utility differences, such as simulated shares, does not: the shortcut flattens the shares toward equality. Here the difference is small; in a market with larger utility gaps it grows. The same shortcut in Python, fitted with scikit-learn's default penalty, gives almost the same numbers ($791 for the long battery and 44.0 percent for the Commute 70), so the penalty matters little; the wrong model of the choice does the damage.

The latent class model is where the two languages part slightly. Its EM code stops after 60 iterations, before the estimates have fully settled, and R's optimizer ends each M-step at a slightly different point than Python's. Run in R, the chapter's latent class code gives class sizes of 64.5 and 35.5 percent, puts 91 percent of true commuters in Class 1, and values the long battery at $1,344 and $230, against Python's 64.6 percent, 92 percent, $1,342, and $229. Every simulated share in the chapter, including Table 10.3, agrees to one decimal. Gaps of this size come from where each optimizer stops, not from the data.

The hierarchical Bayes model shows how much a translation can depend on defaults the reader never sees.

> **Prompt** Translate the hierarchical Bayes fit into R, using a standard package for hierarchical logit models. Run it first with the package's default priors and then with the prior spread of the part-worths scaled down to 0.1. Report the population means beside the true means, and the median willingness to pay for the 100-mile battery computed from each rider's posterior means.

```r
library(bayesm)
set.seed(1)
cbc <- read.csv("data/cbc_choices.csv")
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))
X <- cbind(rivetta  = cbc$brand == "Rivetta",   corwin   = cbc$brand == "Corwin",
           range70  = cbc$range == 70,          range100 = cbc$range == 100,
           middrive = cbc$motor == "Mid-drive", light    = cbc$weight == 50) * 1
X <- cbind(X, price100 = cbc$price_usd / 100)
# one list entry per rider: the chosen bike in each task (1-3) and the 36 x 7 design
lgtdata <- lapply(split(seq_len(nrow(cbc)), cbc$resp), function(r) {
  ch <- matrix(cbc$chosen[r], ncol = 3, byrow = TRUE)
  list(y = max.col(ch), X = X[r, ])
})
fit_hb <- function(prior) {
  out <- rhierMnlRwMixture(Data = list(p = 3, lgtdata = lgtdata), Prior = prior,
                           Mcmc = list(R = 20000, keep = 10, nprint = 0))
  b <- out$betadraw[, , 1001:2000]                       # drop the first half as burn-in
  apply(b, c(1, 2), mean)                                # each rider's posterior mean
}
truth <- read.csv("data/true_individual.csv")
report <- function(bhat, label) {
  w_hb <- -bhat[, 4] / bhat[, 7] * 100
  cat(label, "\n")
  print(round(rbind(mean = colMeans(bhat), true_mean = colMeans(truth[, 3:9])), 3))
  cat(sprintf("Median WTP 100 vs 40 miles: $%.0f\n\n", median(w_hb)))
}
invisible(capture.output(b_default <- fit_hb(list(ncomp = 1))))            # package defaults
invisible(capture.output(b_tight <- fit_hb(list(ncomp = 1, nu = 10, V = 10 * 0.1 * diag(7)))))
report(b_default, "Default prior")
report(b_tight, "Prior spread scaled to 0.1")
```

```text
Default prior 
          rivetta corwin range70 range100 middrive light price100
mean        0.351 -0.045    0.80    1.310    0.687 0.555   -0.192
true_mean   0.243 -0.026    0.65    1.039    0.646 0.488   -0.145
Median WTP 100 vs 40 miles: $695

Prior spread scaled to 0.1 
          rivetta corwin range70 range100 middrive light price100
mean        0.297 -0.054   0.706    1.162    0.614 0.497   -0.159
true_mean   0.243 -0.026   0.650    1.039    0.646 0.488   -0.145
Median WTP 100 vs 40 miles: $742
```

The assistant chose the bayesm package, whose sampler works differently from Python's and whose default prior differs too. With the defaults, every population mean comes out about a quarter too large: 1.31 for the 100-mile battery against Python's 1.09 and a true 1.04, and -0.192 for price against -0.145. This is not a sampler that stopped too soon; running it three times as long gives the same means to within 0.01. The default prior assumes riders differ by about one utility unit on every part-worth, several times the real spread, and with 12 choices per rider the prior carries real weight. Scaling the prior spread down to 0.1 brings the means within about 0.1 of the truth. Willingness to pay moves less, $695 and $742 against Python's $777, because a ratio cancels a scale that inflates both of its parts. Shares in a simulator would not cancel it. A prior is a modeling choice like any other; when an assistant leaves it at a package default, the reader should ask what the default assumes.

The price-label trap of the willingness-to-pay section also crosses languages. R's factor sorts the text labels the same way, "$1,500" before "$2,400" before "$900", and makes "$1,500" the base, exactly as the Python code did; the last line of the output shows it. The two languages agree, and both are wrong in the same way, which is why agreement between languages is a useful check but not a proof. The check that catches this error is reading the coefficients, not comparing them.
