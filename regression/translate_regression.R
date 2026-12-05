# Chapter 4: the interaction model of python/ch04_main.py, translated to R.
# Run from inside the regression/ folder: Rscript translate_regression.R
weekly <- read.csv("data/weekly_sales.csv")
weekly$lp <- log(weekly$price / 3.99)
weekly$li <- log(weekly$income_k / 65)
weekly$region_w <- relevel(factor(weekly$region), ref = "West")
m_int <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + li + region_w + holiday,
            data = weekly)
round(coef(m_int), 3)
newwk <- data.frame(lp = log(3.49 / 3.99), display = 1, feature = 1, ad_spend = 25,
                    li = log(70 / 65), region_w = "West", holiday = 0)
round(exp(predict(m_int, newwk, interval = "prediction")))

# ---- checks reported in the text (not shown in the chapter) ----
cat("\nR-squared:", round(summary(m_int)$r.squared, 4), "\n")
# Same model with all four region dummies plus the intercept: R drops one as aliased
d4 <- sapply(c("Midwest", "Northeast", "South", "West"), function(r) as.numeric(weekly$region == r))
m_all <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + li + holiday + d4, data = weekly)
cat("\nAll four region dummies plus intercept:\n"); print(round(coef(m_all)[grep("d4", names(coef(m_all)))], 3))
# Same model with three dummies and no intercept: R-squared measured against zero
m_noc <- lm(log(units) ~ 0 + lp * display + feature + log1p(ad_spend) + li + holiday +
              d4[, c("Northeast", "South", "West")], data = weekly)
cat("No intercept: log1p(ad) coef", round(coef(m_noc)["log1p(ad_spend)"], 3),
    " R-squared", round(summary(m_noc)$r.squared, 4), "\n")
# Default (alphabetical) reference if relevel is forgotten
m_def <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + li + region + holiday, data = weekly)
cat("Forgetting the West reference, South coefficient:", round(coef(m_def)["regionSouth"], 3), "\n")
