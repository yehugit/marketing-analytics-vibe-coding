# Chapter 4. Regression and Market Response: What Drives Sales?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

The interaction model is the chapter's main analysis, so it is the one to translate.

> **Prompt** Translate the interaction model of this chapter, with West as the reference region, into R. Report the same coefficients and the prediction interval for the new week.

```r
weekly <- read.csv("data/weekly_sales.csv")
weekly$lp <- log(weekly$price / 3.99)
weekly$li <- log(weekly$income_k / 65)
weekly$region_w <- relevel(factor(weekly$region), ref = "West")
m_int <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + li + region_w + holiday,
            data = weekly)
round(coef(m_int), 3)
round(summary(m_int)$r.squared, 3)
newwk <- data.frame(lp = log(3.49 / 3.99), display = 1, feature = 1, ad_spend = 25,
                    li = log(70 / 65), region_w = "West", holiday = 0)
round(exp(predict(m_int, newwk, interval = "prediction")))
```

```text
      (Intercept)                lp           display           feature 
            5.387            -1.781             0.312             0.087 
  log1p(ad_spend)                li   region_wMidwest region_wNortheast 
            0.085             0.997            -0.051             0.101 
    region_wSouth           holiday        lp:display 
           -0.150             0.204            -0.579 
[1] 0.819
  fit lwr upr
1 634 474 849
```

The chapter's Python code used the formula interface, and R's regression function works the same way: it adds an intercept, turns a text column such as region into dummies with the alphabetically first category as the reference, and reads the same model formula. The translation therefore needs one decision stated outright, West as the reference region; left to the default, the South coefficient comes out at -0.099, a comparison with the Midwest. With West set, every coefficient matches the Python output to the last digit printed, and so does the prediction interval for the new week, 474 to 849 bags. The two agree to the 13th decimal place, because least squares has one exact answer and both languages compute it.

The two languages part ways when code skips the formula. Python's array interface, sm.OLS(), takes an outcome and a table of predictors exactly as given. It adds no intercept unless told to with sm.add_constant(), and the dummies must be built by hand, usually with pandas' get_dummies(). An assistant that writes Python this way, or translates R code into it line by line, can produce either of two plausible versions that run without errors. Table 4.3 compares them with the formula version, with R, and with the truth. All four versions, with their outputs, are in the chapter's folder on GitHub.

The two array-style versions, beside the formula version, give the Python columns of the table:

```python
w = weekly.assign(log1p_ad=np.log1p(weekly["ad_spend"]),
                  lp_display=weekly["lp"] * weekly["display"])
cols = ["lp", "display", "feature", "log1p_ad", "li", "holiday", "lp_display"]
X_all = sm.add_constant(pd.concat([w[cols], pd.get_dummies(w["region"], dtype=float)], axis=1))
with warnings.catch_warnings(record=True) as caught:      # keep the warning statsmodels issues
    warnings.simplefilter("always")
    m_all = sm.OLS(np.log(w["units"]), X_all).fit()       # all four region dummies and a constant
print("Warning:", caught[0].message)
X_nc = pd.concat([w[cols], pd.get_dummies(w["region"], drop_first=True, dtype=float)], axis=1)
m_nc = sm.OLS(np.log(w["units"]), X_nc).fit()             # first region dropped, no constant

def key_numbers(m, names):
    p = m.params.rename(names)
    return [p["lp"], p["display"], p["log1p_ad"], p["South"],
            p["South"] - p.get("West", 0), p.get("const", np.nan), m.rsquared]

formula_names = {"np.log1p(ad_spend)": "log1p_ad", "region_w[T.South]": "South",
                 "Intercept": "const"}
print(pd.DataFrame({"formula": key_numbers(m_int, formula_names),
                    "get_dummies + add_constant": key_numbers(m_all, {}),
                    "drop_first, no constant": key_numbers(m_nc, {})},
                   index=["price elasticity", "display", "log(1 + advertising)", "South",
                          "South minus West", "constant", "R-squared"]).round(3).to_string())
```

Running it prints:

```text
Warning: The design matrix is rank-deficient. The model parameters are not uniquely determined.
                      formula  get_dummies + add_constant  drop_first, no constant
price elasticity       -1.781                      -1.781                   -1.815
display                 0.312                       0.312                    0.452
log(1 + advertising)    0.085                       0.085                    1.511
South                  -0.150                       0.948                    1.156
South minus West       -0.150                      -0.150                   -0.332
constant                5.387                       4.289                      NaN
R-squared               0.819                       0.819                    0.953
```

**Table 4.3.** The interaction model in Python and R, and two array-style Python versions

| Quantity | Python formula | R lm() | get_dummies + add_constant | get_dummies(drop_first) without constant | True |
|---|---|---|---|---|---|
| Price elasticity, not on display | -1.781 | -1.781 | -1.781 | -1.815 | -1.80 |
| Display lift at $3.99 (log points) | 0.312 | 0.312 | 0.312 | 0.452 | 0.30 |
| Log(1 + advertising) | 0.085 | 0.085 | 0.085 | 1.511 | 0.08 |
| Coefficient reported for South | -0.150 | -0.150 | 0.948 | 1.156 | -0.15 |
| South minus West | -0.150 | -0.150 | -0.150 | -0.332 | -0.15 |
| Intercept (constant) | 5.387 | 5.387 | 4.289 | none | 5.40 |
| R-squared reported | 0.819 | 0.819 | 0.819 | 0.953 |  |

R and the formula version agree to every digit, as the output above shows. The two array-style versions differ for reasons that have nothing to do with statistics and everything to do with defaults.

The first array-style version calls get_dummies() on region, which by default makes a column for every one of the four regions, and then adds a constant. That is the duplication the section on categories warned about: the four region columns sum to the constant column, so no unique set of coefficients exists. R would have refused to estimate one of the coefficients and reported it as missing. statsmodels instead issues a warning, "The design matrix is rank-deficient. The model parameters are not uniquely determined," and returns one of the infinitely many solutions. The price, display, and advertising coefficients are unaffected, and so are the differences between regions. But the region coefficients themselves (0.948 for South, 1.097 for West) and the constant are arbitrary splits of the same total, and an assistant reading them as region effects would report that every region sells about 2.6 times the baseline. A warning printed to a console is easy for an assistant to pass over in its summary.

The second version fixes the dummies with drop_first=True but forgets the constant. The model is then forced through zero when every predictor is zero, and every coefficient bends to compensate: the advertising coefficient becomes 1.51 instead of 0.085, and the South-West gap doubles. The reported R-squared rises to 0.953, because without an intercept statsmodels measures fit against zero rather than against the average, a different and much easier standard. The worse model reports the better fit. R does exactly the same when told to drop the intercept: the advertising coefficient is again 1.51 and the R-squared 0.953.

Neither version is a bug in Python. Each is a default doing what it was designed to do. The test that catches both is the one this chapter has used throughout: compare the key numbers with a version you trust, such as the R translation, and with the known truth, and read any warning before reading the coefficients.
