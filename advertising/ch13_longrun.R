# Chapter 13: long-run effects of advertising in R (Same Analysis in R).
# Run from the chapter folder: Rscript ch13_longrun.R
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
