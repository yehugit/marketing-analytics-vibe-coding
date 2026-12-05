# Chapter 3. Consumer Choice Models: How Do Customers Choose?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The logit fitter and the purchase-count models translate directly into R.

> **Prompt**
>
> Translate the chapter's Python analysis into R: the elimination-by-aspects simulation, the logit model with choice sets from page views, the model with a last-purchase indicator, the negative binomial fit to year-2 purchase counts, and the four-week reach. Print every estimate.

The assistant's translation, condensed, with the logit function written out as in Python:

```r
suppressPackageStartupMessages(library(MASS))
brands <- c("Tallow Creek", "Northmoor", "Pinebarrow", "Saltcrest")
shelf <- data.frame(product = c("A", "B", "C", "D", "E"), taste = c(8, 9, 6, 7, 9),
                    price = c(3.29, 3.99, 2.49, 2.99, 3.49), sugar_g = c(6, 14, 4, 9, 11),
                    caffeine = c(150, 200, 120, 180, 210))
aspects <- list(tasty = shelf$taste >= 8, cheap = shelf$price <= 3.00,
                low_sugar = shelf$sugar_g <= 8, strong = shelf$caffeine >= 180)
w <- c(tasty = 0.4, cheap = 0.3, low_sugar = 0.2, strong = 0.1)
pick <- function(alive) {
  idx <- which(alive)
  idx[sample.int(length(idx), 1)]   # not sample(which(alive), 1)
}
pick_naive <- function(alive) sample(which(alive), 1)
eba_share_A <- function(pick_fun) {   # 20,000 shoppers; share choosing product A
  set.seed(3101)
  picks <- replicate(20000, {
    alive <- rep(TRUE, nrow(shelf)); left <- names(w)
    while (sum(alive) > 1 && length(left) > 0) {
      a <- sample(left, 1, prob = w[left]); left <- setdiff(left, a)
      keep <- alive & aspects[[a]]
      if (any(keep)) alive <- keep
    }
    pick_fun(alive)
  })
  mean(picks == 1)
}

pu <- read.csv("data/purchases.csv"); prices <- read.csv("data/prices.csv")
hh <- read.csv("data/households.csv")
pu <- pu[order(pu$household_id, pu$week), ]
pu$last_brand <- ave(pu$brand, pu$household_id, FUN = function(b) c(NA, head(b, -1)))
build <- function(pu) {   # year-2 occasions: brand matrices and page-view choice sets
  y2 <- pu[pu$week > 52 & !is.na(pu$last_brand), ]
  wide <- function(col) sapply(brands, function(b) {
    pb <- prices[prices$brand == b, ]; pb[[col]][match(y2$week, pb$week)] })
  y <- match(y2$brand, brands)
  avail <- as.matrix(hh[match(y2$household_id, hh$household_id), grep("^viewed", names(hh))])
  avail[cbind(seq_along(y), y)] <- 1; avail[rowSums(avail) == 0, ] <- 1
  list(y = y, avail = avail, X = list(price = wide("price"), promo = wide("promo"),
       last_purchase = outer(y2$last_brand, brands, "==") * 1))
}
fit_mnl <- function(X, y, avail) {   # logit by maximum likelihood; intercepts for brands 2-4
  n <- length(y); Y <- diag(4)[y, ]
  probs <- function(th) {
    V <- matrix(c(0, th[1:3]), n, 4, byrow = TRUE)
    for (i in seq_along(X)) V <- V + th[3 + i] * X[[i]]
    V[avail == 0] <- -Inf                     # brands outside the choice set
    E <- exp(V - apply(V, 1, max)); E / rowSums(E)
  }
  nll <- function(th) -sum(log(probs(th)[cbind(1:n, y)]))
  grad <- function(th) { R <- Y - probs(th); -c(colSums(R)[2:4], sapply(X, function(x) sum(R * x))) }
  fit <- optim(rep(0, 3 + length(X)), nll, grad, method = "BFGS", hessian = TRUE,
               control = list(maxit = 1000, reltol = 1e-12))
  data.frame(term = c(paste("brand:", brands[2:4]), names(X)), estimate = round(fit$par, 3),
             std_error = round(sqrt(diag(solve(fit$hessian))), 4))
}
B <- build(pu)
cat("Page-view model:\n"); print(fit_mnl(B$X[1:2], B$y, B$avail))
m_last <- fit_mnl(B$X, B$y, B$avail)
pu_bad <- pu; pu_bad$last_brand <- c(NA, head(pu$brand, -1))   # lag without grouping
Bb <- build(pu_bad)
m_bad <- fit_mnl(Bb$X, Bb$y, Bb$avail)
cat(sprintf("Last-purchase coefficient: within household %.3f, without grouping %.3f\n",
            m_last$estimate[6], m_bad$estimate[6]))
counts <- as.numeric(table(factor(pu$household_id[pu$week > 52], levels = hh$household_id)))
nb <- glm.nb(counts ~ 1); r <- nb$theta; mu4 <- mean(counts) * 4 / 52
cat(sprintf("glm.nb theta (the shape r): %.3f\n", r))
cat(sprintf("Four-week reach %.1f%%; with prob entered as mu/(r + mu) %.1f%%\n",
            100 * (1 - dnbinom(0, size = r, mu = mu4)),
            100 * (1 - dnbinom(0, size = r, prob = mu4 / (r + mu4)))))
cat(sprintf("Elimination by aspects, share choosing A: %.3f; with sample(which(alive), 1) %.3f\n",
            eba_share_A(pick), eba_share_A(pick_naive)))
```

It prints:

```text
Page-view model:
               term estimate std_error
1  brand: Northmoor   -0.320    0.0440
2 brand: Pinebarrow   -0.689    0.1081
3  brand: Saltcrest    0.283    0.0356
4             price   -1.276    0.1409
5             promo    0.468    0.0829
Last-purchase coefficient: within household 0.890, without grouping 0.887
glm.nb theta (the shape r): 0.891
Four-week reach 43.6%; with prob entered as mu/(r + mu) 48.6%
Elimination by aspects, share choosing A: 0.376; with sample(which(alive), 1) 0.508
```

The translation of the logit model mirrors the Python function line for line. Three steps carry most of the risk. The first finds each household's previous brand, which must be looked up within each household:

```r
pu$last_brand <- ave(pu$brand, pu$household_id, FUN = function(b) c(NA, head(b, -1)))
```

The second passes the negative binomial's parameters to R's distribution functions, which take either the mean or a probability:

```r
reach <- 1 - dnbinom(0, size = r, mu = mu4)   # or prob = r / (r + mu4)
```

The third is the small function at the end of the elimination-by-aspects simulation that draws one product from those still standing:

```r
pick <- function(alive) {
  idx <- which(alive)
  idx[sample.int(length(idx), 1)]   # not sample(which(alive), 1)
}
```

Table 3.5 compares the results with Python and with the truth, including three translations an assistant could plausibly write.

The Python figures in the table that no earlier block printed, and the exact elimination-by-aspects shares, come from these lines:

```python
def eba_exact(alive, left, prob, out):   # follow every order in which aspects can be drawn
    if alive.sum() <= 1 or not left:
        idx = np.flatnonzero(alive); out[idx] += prob / len(idx); return
    tot = sum(w[a] for a in left)
    for a in left:
        keep = alive & aspects[a].to_numpy()
        eba_exact(keep if keep.any() else alive, [x for x in left if x != a], prob * w[a] / tot, out)

exact = np.zeros(len(shelf)); eba_exact(np.ones(len(shelf), bool), list(w), 1.0, exact)
print("Exact elimination-by-aspects shares:", *exact.round(3))
print(f"Negative binomial dispersion as statsmodels reports it: alpha = {nb.params[1]:.3f}")
print(f"Four-week reach with the probability entered as mu/(r + mu): "
      f"{100 * (1 - stats.nbinom.pmf(0, r, mu4 / (r + mu4))):.1f}%")
pu_bad = pu.copy(); pu_bad["last_brand"] = pu_bad["brand"].shift(1)   # not grouped by household
y2_bad = pu_bad[(pu_bad.week > 52) & pu_bad.last_brand.notna()].reset_index(drop=True)
M_bad = occasion_matrices(y2_bad, prices)
v_bad = hh.set_index("household_id").loc[y2_bad.household_id, view_cols].to_numpy().copy()
o = np.arange(len(M_bad["y"])); v_bad[o, M_bad["y"]] = 1; v_bad[v_bad.sum(axis=1) == 0, :] = 1
m_bad = fit_mnl({"price": M_bad["P"], "promo": M_bad["PR"], "last_purchase": M_bad["last"]},
                M_bad["y"], avail=v_bad)
print(f"Previous brand taken without grouping: {len(y2_bad)} occasions, "
      f"last-purchase coefficient {m_bad.estimate.iloc[5]:.3f}")
```

It prints:

```text
Exact elimination-by-aspects shares: 0.381 0.095 0.286 0.143 0.095
Negative binomial dispersion as statsmodels reports it: alpha = 1.122
Four-week reach with the probability entered as mu/(r + mu): 48.6%
Previous brand taken without grouping: 31354 occasions, last-purchase coefficient 0.887
```

**Table 3.5.** The chapter's estimates in Python and R.

| Quantity | Python | R | Truth |
|---|---|---|---|
| Saltcrest intercept, page-view model | 0.283 | 0.283 | 0.400 |
| Price coefficient, page-view model | -1.276 | -1.276 | -1.500 |
| Last-purchase coefficient, previous brand found within household | 0.890 | 0.890 | 0.400 |
| Negative binomial dispersion as reported | alpha = 1.122 | theta = 0.891 | r = 0.900 |
| Four-week reach, negative binomial | 43.6% | 43.6% | 43.9% observed |
| Elimination by aspects, share choosing A | 0.383 | 0.376 | 0.381 exact |
| Last-purchase coefficient, previous brand taken without grouping by household | 0.887 | 0.887 | 0.400 |
| Four-week reach, probability entered as mu/(r + mu) | 48.6% | 48.6% | 43.9% observed |
| Elimination by aspects, share choosing A, survivor drawn with sample(which(alive), 1) | not applicable | 0.508 | 0.381 exact |

The faithful translation matches Python to three decimals in every logit and negative binomial row, because both languages maximize the same likelihood on the same rows; any gap from the truth comes from the model, not the language. The elimination-by-aspects shares differ slightly, 0.383 against 0.376, because the two languages draw different random numbers from the same seed. Both sit within simulation error of the exact value, 0.381, which can be computed by following every order in which the aspects can be drawn.

The dispersion row is the same estimate in two disguises. R's glm.nb reports theta, which is the shape r. Python's statsmodels reports alpha, which is 1 divided by r: 1 divided by 1.122 is 0.891. An analyst comparing the printed numbers would conclude the two languages disagree, or worse, plug alpha into a formula that expects r.

The last three rows are translation errors; the first two can be made in either language. Taking the previous brand without grouping by household is the missing-line error Chapter 2 found in session gaps: each household's first purchase inherits the last brand of the household above it. In year 2 that happens on 153 occasions, and the coefficient barely moves, from 0.890 to 0.887. The smallness of the change is the danger: no output signals the error, and it would grow in a panel with fewer purchases per household. The probability row is more serious. Both languages can write the negative binomial in terms of a probability that equals r divided by (r plus the mean); entering its complement instead produces a distribution with the wrong mean and a reach of 48.6 percent. R's function also accepts the mean directly, which avoids the slip; Python's accepts only the probability. A one-line check, that the fitted distribution's mean equals the sample mean, catches it in either language.

The last row is an error only R makes. Given a single whole number k, R's sampling function draws from 1 to k instead of returning k. When one product survives elimination, the faulty line picks among the first k products, so A, the first product on the shelf, wins half the time instead of four times in ten. Nothing warns that anything went wrong. Python's version receives an array even when one product survives, so it returns that product. Any R code that samples from a set that can shrink to one item should draw a position within the set.
