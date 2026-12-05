# Chapter 20. Synthetic Respondents: Can AI Stand In for Customers?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

> **Prompt**
>
> Translate the survey and conjoint analyses of this chapter into R. Report the synthetic mean and standard error, the recommended price, the calibrated gap between the youngest and oldest age groups and the calibrated price, willingness to pay for organic from the human conjoint data, and predicted market shares for three products: a 16-ounce lightly sweet organic bottle at $4.49, a 12-ounce unsweetened conventional bottle at $3.49, and a 16-ounce lightly sweet conventional bottle at $3.99. For comparison, also fit an ordinary logistic regression that treats each option shown as a separate yes-or-no outcome, and report its willingness to pay for organic and its predicted probabilities for the same three products.

The survey part translates line for line. The conjoint part is where a translation can go quietly wrong. The Python code fits a conditional logit, in which each choice is made among the three options shown together. R's built-in model functions do not include one, so the code below writes its likelihood directly. An assistant may instead reach for R's built-in logistic regression, treating every option as a separate yes-or-no row. The code below fits both, so the two can be compared:

```r
suppressMessages(library(dplyr))
ss <- read.csv("data/synthetic_survey.csv"); pilot <- read.csv("data/human_pilot.csv")
w <- ss$wtp_answer
cat(sprintf("Synthetic mean %.3f, standard error %.4f\n", mean(w), sd(w) / sqrt(length(w))))
grid <- seq(2.49, 6.49, by = 0.25)
best <- function(w) grid[which.max((grid - 1.80) * sapply(grid, function(p) mean(w >= p)))]
cat(sprintf("Recommended price, synthetic survey: %.2f\n", best(w)))

# calibration to the 200-person pilot, spread restored with 50 random draws per persona
cells <- function(d) d %>% group_by(age, income) %>% summarise(m = mean(wtp_answer), n = n(), .groups = "drop")
cmp <- inner_join(cells(ss), cells(pilot), by = c("age", "income"), suffix = c("_syn", "_pilot"))
fit <- lm(m_pilot ~ m_syn, data = cmp, weights = n_pilot)
cm <- predict(fit, newdata = data.frame(m_syn = ave(w, ss$age, ss$income)))
set.seed(20)
cal <- rep(cm, each = 50) + rnorm(50 * length(w), 0, sqrt(max(var(pilot$wtp_answer) - var(cm), 0)))
cat(sprintf("Calibrated: gap 18-34 minus 55+ %.2f, price %.2f\n",
  mean(cal[rep(ss$age == "18-34", each = 50)]) - mean(cal[rep(ss$age == "55+", each = 50)]), best(cal)))

# conjoint: conditional logit, each task a choice among the options shown together
fit_mnl <- function(d) {
  X <- as.matrix(d[, c("size16", "sweet", "organic", "price")])
  grp <- paste(d$resp, d$task)
  nll <- function(b) {
    v <- as.vector(X %*% b)
    -sum((v - ave(v, grp, FUN = function(z) log(sum(exp(z)))))[d$chosen == 1])
  }
  setNames(optim(rep(0, 4), nll, method = "BFGS")$par, colnames(X))
}
d <- read.csv("data/cbc_human.csv")
b <- fit_mnl(d)
P <- data.frame(size16 = c(1, 0, 1), sweet = c(1, 0, 1), organic = c(1, 0, 0), price = c(4.49, 3.49, 3.99))
u <- as.matrix(P) %*% b
cat(sprintf("Conditional logit: organic WTP %.3f; shares %s\n", -b["organic"] / b["price"],
  paste(sprintf("%.3f", exp(u) / sum(exp(u))), collapse = ", ")))

# the row-level shortcut: each option as a separate yes-or-no row
g <- glm(chosen ~ size16 + sweet + organic + price, family = binomial, data = d)
pr <- predict(g, newdata = P, type = "response")
cat(sprintf("Row-level logistic: organic WTP %.3f; probabilities %s (sum %.3f)\n",
  -coef(g)["organic"] / coef(g)["price"], paste(sprintf("%.3f", pr), collapse = ", "), sum(pr)))
```

Running it prints:

```text
Synthetic mean 4.487, standard error 0.0215
Recommended price, synthetic survey: 3.99
Calibrated: gap 18-34 minus 55+ 0.51, price 3.74
Conditional logit: organic WTP 0.461; shares 0.331, 0.322, 0.347
Row-level logistic: organic WTP 0.460; probabilities 0.380, 0.376, 0.392 (sum 1.148)
```

The Python column of Table 20.4 comes from the chapter's earlier blocks and from one more, which reuses the human conditional logit h fitted earlier in the chapter:

> **Prompt**
>
> Using the human conditional logit fitted earlier, report its willingness to pay for organic and predict market shares for the same three products. Then fit the row-level logistic regression with no penalty, as R does, and report its willingness to pay for organic and its predicted probabilities for the three products.

```python
P = pd.DataFrame([[1, 1, 1, 4.49], [0, 0, 0, 3.49], [1, 1, 0, 3.99]], columns=X_COLS)
u = np.exp(P @ h.params)
f3 = lambda x: ", ".join(f"{v:.3f}" for v in x)
print(f"Conditional logit: organic WTP {-h.params['organic'] / h.params['price']:.3f}; shares {f3(u / u.sum())}")
d = pd.read_csv("data/cbc_human.csv")
lr = LogisticRegression(C=np.inf, tol=1e-10).fit(d[X_COLS], d["chosen"])   # no penalty, as in R
b, pr = lr.coef_[0], lr.predict_proba(P)[:, 1]
print(f"Row-level logistic: organic WTP {-b[2] / b[3]:.3f}; probabilities {f3(pr)} (sum {pr.sum():.3f})")
```

Running it prints:

```text
Conditional logit: organic WTP 0.461; shares 0.331, 0.322, 0.347
Row-level logistic: organic WTP 0.460; probabilities 0.380, 0.376, 0.392 (sum 1.148)
```

Table 20.4. Python, R, and true values

| Quantity | Python | R | True value |
|---|---|---|---|
| Synthetic mean willingness to pay | $4.487 | $4.487 | $3.715 (population) |
| Standard error of the synthetic mean | 0.0215 | 0.0215 | not applicable |
| Recommended price, synthetic survey | $3.99 | $3.99 | $3.74 |
| Calibrated gap, ages 18-34 minus 55+ | $0.52 | $0.51 | $0.65 |
| Recommended price, calibrated synthetic answers | $3.74 | $3.74 | $3.74 |
| Organic WTP, human conjoint, conditional logit | $0.461 | $0.461 | $0.393 |
| Organic WTP, human conjoint, row-level logistic regression | $0.460 | $0.460 | $0.393 |
| Shares of the three bottles, conditional logit | 0.331, 0.322, 0.347 (sum 1.000) | 0.331, 0.322, 0.347 (sum 1.000) | 0.31, 0.35, 0.34 |
| Shares of the three bottles, row-level logistic regression | 0.380, 0.376, 0.392 (sum 1.148) | 0.380, 0.376, 0.392 (sum 1.148) | 0.31, 0.35, 0.34 |

Most rows match exactly. The means, standard errors, and recommended prices involve no random draws, and both languages divide by n minus 1 for the standard deviation: pandas does so by default, as R does, while numpy's own standard deviation divides by n, a difference invisible with 2,000 answers but not with 20. Both languages maximize the same conditional logit likelihood, so its coefficients, willingness to pay, and shares agree to three decimals. The calibrated gap differs by a cent because calibration restores the person-level spread with random draws, and R and Python produce different draws from the same seed. That difference is Monte Carlo error, the same kind of error as the synthetic standard error in Halden's survey, and it shrinks as more draws are taken; the scripts take 50 per persona. It cannot settle the calibrated price, which is a near tie between $3.74 and $3.99, as the section on validating against people showed. Both languages land on $3.74 with these seeds, but another seed in either language could give $3.99. The row-level logistic regressions match as well, but only because the Python code turns off the small penalty that its logistic regression adds by default and fits until the estimates stop changing. With the default settings, Python reports $0.459 instead of $0.460.

The row-level logistic regression is the instructive gap, and it is the same trap in either language. Its willingness to pay for organic, $0.460 in both languages, is almost identical to the correct $0.461, because ignoring the choice sets shrinks every coefficient by a similar proportion and the ratio survives. Its "shares" do not survive. Probabilities from separate yes-or-no rows are not shares of a choice among three options, so they add to 115 percent. An assistant that prints them as market shares has produced a number that cannot be true, and a reader who checks the sum catches it in seconds. The repair is to fit the conditional logit, or at minimum to divide each probability by the sum within the choice set. As in every chapter, getting code in either language is easy; getting the right answer means knowing what the model assumes.
