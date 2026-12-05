# Chapter 13. Advertising and Attribution: Is the Advertising Working?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The carryover estimation earlier in this chapter is the chapter's most consequential analysis, so it is the one to translate.

> **Prompt**
>
> Translate the carryover estimation in python/ch13_main.py into R. Keep the same grid of carryover rates, the same model with the holiday indicator, and the same report of lambda, the ad stock coefficient, long-run sales per advertising dollar, and the return at a 35 percent margin.

The assistant's translation keeps the explicit loop for ad stock and fits each regression with a formula that includes an intercept, as the Python code does:

```r
mossgrove <- read.csv("data/mossgrove_weekly.csv")
adstock <- function(spend, lambda) {
  stock <- numeric(length(spend)); stock[1] <- spend[1]
  for (t in 2:length(spend)) stock[t] <- spend[t] + lambda * stock[t - 1]
  stock
}
grid <- seq(0, 0.95, by = 0.01)
sse <- sapply(grid, function(l) {
  mossgrove$adstock <- adstock(mossgrove$spend, l)
  sum(resid(lm(sales ~ adstock + holiday, data = mossgrove))^2)
})
best <- grid[which.min(sse)]
mossgrove$adstock <- adstock(mossgrove$spend, best)
b <- coef(lm(sales ~ adstock + holiday, data = mossgrove))[["adstock"]]
print(round(c(lambda = best, beta = b, sales_per_dollar = b / (1 - best),
              roi = 0.35 * b / (1 - best) - 1), 3))
```

It prints:

```text
          lambda             beta sales_per_dollar              roi
           0.590            1.028            2.508           -0.122
```

Every number matches the Python output, and the coefficients agree to eleven significant digits, because both languages fit the same least-squares regression to the same 156 rows. The break-even search in R matches too. The chapter's random steps are another matter. R and Python use different random number generators, so the same seed produces different draws. R's version of the Monte Carlo simulation, with seed 3034, reports a mean return of 15.3 percent and a 16.8 percent chance of a loss, against 15.6 and 16.3 percent in Python. The repeated geographic tests and the random tie-breaks between display and social in Table 13.2 also come out differently in R. Neither set of draws is more correct, and none of the chapter's conclusions changes.

A second language is also a check on the first. Two other Python versions of the carryover estimation, each of which an assistant could plausibly write, run without errors and give very different answers. The code below fits both, reusing the grid and the ad stock function from earlier in the chapter:

```python
def fit_version(make_stock, intercept=True):
    fits = []
    for lam in LAMBDAS:
        x = make_stock(mossgrove["spend"].to_numpy(dtype=float), lam)
        if intercept:
            m = smf.ols("sales ~ adstock + holiday", data=mossgrove.assign(adstock=x)).fit()
        else:                                    # array interface, no constant added
            m = sm.OLS(mossgrove["sales"], np.column_stack([x, mossgrove["holiday"]])).fit()
        fits.append((m.ssr, lam, m.params.iloc[1] if intercept else m.params.iloc[0]))
    _, lam, b = min(fits)
    return pd.Series({"lambda": lam, "beta": b, "sales_per_dollar": b / (1 - lam),
                      "roi": 0.35 * b / (1 - lam) - 1})

ewm_stock = lambda spend, lam: pd.Series(spend).ewm(alpha=1 - lam).mean().to_numpy()
print(pd.DataFrame({"sm.OLS without add_constant()": fit_version(adstock, intercept=False),
                    "ad stock from ewm()": fit_version(ewm_stock)}).T.round(3))
```

```text
                               lambda   beta  sales_per_dollar    roi
sm.OLS without add_constant()    0.90  0.736             7.363  1.577
ad stock from ewm()              0.59  2.491             6.076  1.126
```

Table 13.3. Mossgrove's carryover analysis in Python, in R, and in two other Python versions, with the true values

| Version | Carryover rate | Sales per dollar of ad stock | Sales per advertising dollar | Return |
|---|---|---|---|---|
| True values | 0.60 | 1.000 | 2.500 | -12.5% |
| Python, chapter code with holiday indicator | 0.59 | 1.028 | 2.508 | -12.2% |
| R translation | 0.59 | 1.028 | 2.508 | -12.2% |
| Python, sm.OLS without add_constant() | 0.90 | 0.736 | 7.363 | +157.7% |
| Python, ad stock from pandas ewm() | 0.59 | 2.491 | 6.076 | +112.6% |
| Break-even click-through rate, Python brentq() and R uniroot() |  |  |  | 0.7792% in both |

The chapter code and its R translation differ from the true values only because the data contain random noise, and they match each other to every digit shown. Both compute ad stock with an explicit loop, and both fit the regression with a formula, smf.ols("sales ~ adstock + holiday") in Python and lm() in R, which includes an intercept automatically.

The first divergent version fits the regression with statsmodels' array interface, sm.OLS(y, X). That interface fits exactly the columns it is given and adds no intercept unless told to with sm.add_constant(). Without an intercept, the model must pass through zero: it assumes Mossgrove sells nothing when it does not advertise and it is not the holiday season. The only way to fit sales of $150,000 a week under that assumption is to attribute them to ad stock, so the grid search pushes the carryover rate up to 0.90, which piles up a large ad stock even in quiet weeks. The return becomes +157.7 percent.

The second divergent version computes ad stock with pandas' ewm() method, which looks like the right tool: it computes an exponentially weighted series, and an assistant that knows ad stock is exponential decay may reach for it. But ewm(...).mean() computes a weighted average of past spending, not an accumulated stock. Its default setting, adjust=True, divides by the sum of the weights. A small test shows the difference, with spending of 100 in weeks 1 and 2 and lambda = 0.5:

> **Prompt**
>
> Test the three ways of computing ad stock on a tiny case: spending of 100 in weeks 1 and 2, nothing after, and lambda = 0.5. Print the loop version, ewm() with its default settings, and ewm() with adjust=False.

```python
s = np.array([100.0, 100.0, 0, 0])
print("loop:               ", adstock(s, 0.5))
print("ewm default:        ", pd.Series(s).ewm(alpha=0.5).mean().to_numpy().round(2))
print("ewm adjust=False:   ", pd.Series(s).ewm(alpha=0.5, adjust=False).mean().to_numpy())
```

It prints:

```text
loop:                [100.  150.   75.   37.5]
ewm default:         [100.   100.    42.86  20.  ]
ewm adjust=False:    [100. 100.  50.  25.]
```

The averaged series is smaller than true ad stock, so the regression compensates with a larger coefficient, 2.491 instead of 1.028, and the long-run calculation of the ad stock section, which assumes an accumulated stock, then overstates the return. Even the setting adjust=False does not help: it scales each new week's spending by 1 - lambda.

Neither divergence is a bug in Python. Each is a documented default doing exactly what it was designed to do, applied to a question it was not designed for. The test that catches both is the one the ad stock section recommended for the ad stock function: feed the ad stock code a tiny case whose answer you can compute by hand, and compare results across versions before trusting any of them.

### Long-Run Effects in R

Base R has no vector autoregression function, so the translation fits the two regressions directly; the tseries package supplies the unit root test.

> **Prompt**
>
> Translate the long-run analysis into R: the level regression, unit root tests on the levels and the growth rates, a vector autoregression with one month of past values, Granger tests in both directions, and the cumulative response to a one-time 10 percent rise in ad spending.

```r
suppressMessages(library(tseries))                 # adf.test(): unit root test

mm <- read.csv("data/mossgrove_monthly.csv")
mm$log_sales <- log(mm$sales); mm$log_ads <- log(mm$ad_spend)
level <- lm(log_sales ~ log_ads, data = mm)
cat(sprintf("Level regression elasticity: %.2f, R-squared %.2f\n",
            coef(level)["log_ads"], summary(level)$r.squared))

g <- data.frame(sales_growth = diff(mm$log_sales), ad_growth = diff(mm$log_ads))
for (v in c("log_sales", "log_ads")) cat(v, "unit root test p-value:",
  round(suppressWarnings(adf.test(mm[[v]])$p.value), 3), "\n")
for (v in names(g)) cat(v, "unit root test p-value:",
  round(suppressWarnings(adf.test(g[[v]])$p.value), 3), "\n")

# Vector autoregression with one month of past values: one regression per series
n <- nrow(g)
d <- data.frame(sales = g$sales_growth[-1], ads = g$ad_growth[-1],
                sales_lag = g$sales_growth[-n], ads_lag = g$ad_growth[-n])
eq_sales <- lm(sales ~ sales_lag + ads_lag, data = d)
eq_ads <- lm(ads ~ sales_lag + ads_lag, data = d)
print(round(rbind(ad_growth = coef(eq_ads), sales_growth = coef(eq_sales)), 3))
cat(sprintf("Does ad_growth help predict sales_growth? p-value %.4f\n",
            anova(lm(sales ~ sales_lag, data = d), eq_sales)$`Pr(>F)`[2]))
cat(sprintf("Does sales_growth help predict ad_growth? p-value %.4f\n",
            anova(lm(ads ~ ads_lag, data = d), eq_ads)$`Pr(>F)`[2]))

# Cumulative response to a one-time 10% rise in ad spending
A <- rbind(coef(eq_ads)[c("ads_lag", "sales_lag")], coef(eq_sales)[c("ads_lag", "sales_lag")])
r <- c(ads = 0.10, sales = 0); cum <- r; path <- matrix(NA, 37, 2)
path[1, ] <- cum
for (h in 2:37) { r <- as.vector(A %*% r); cum <- cum + r; path[h, ] <- cum }
months <- c(0, 1, 2, 3, 6, 12, 24, 36)
print(data.frame(months_after = months, ads_pct = round(100 * path[months + 1, 1], 2),
                 sales_pct = round(100 * path[months + 1, 2], 2)))
```

```text
Level regression elasticity: 1.02, R-squared 0.93
log_sales unit root test p-value: 0.583 
log_ads unit root test p-value: 0.864 
sales_growth unit root test p-value: 0.038 
ad_growth unit root test p-value: 0.01 
             (Intercept) sales_lag ads_lag
ad_growth          0.000     0.878  -0.149
sales_growth       0.004     0.213   0.128
Does ad_growth help predict sales_growth? p-value 0.0009
Does sales_growth help predict ad_growth? p-value 0.0000
  months_after ads_pct sales_pct
1            0   10.00      0.00
2            1    8.51      1.28
3            2    9.86      1.36
4            3    9.73      1.55
5            6    9.94      1.61
6           12    9.95      1.62
7           24    9.95      1.62
8           36    9.95      1.62
```

R reproduces the level regression, the coefficients, and the impulse response exactly, and the Granger p-values to within 0.0001. The unit root p-values differ because R's test uses a fixed number of past months, always allows a trend, and reports any p-value below 0.01 as 0.01; the conclusions are the same. Fitting the vector autoregression as two ordinary regressions also shows how little is inside it: each series regressed on last month's values of both.
