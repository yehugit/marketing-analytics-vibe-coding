# structure_checks.R
# Data-structure checks for Chapter 4: the same prices at two units of
# observation, and how many distinct advertising values the weekly file holds.
# Run from inside the regression folder.

suppressMessages(library(sandwich))
weekly <- read.csv("data/weekly_sales.csv")
sy     <- read.csv("data/store_year.csv")

# ---- a few weekly rows for one store, and its store-year row ----
s1 <- weekly[weekly$store_id == "S001", c("store_id", "week", "price", "display", "units")]
promo_week <- s1$week[which(s1$price < max(s1$price))[1]]
show <- s1[s1$week %in% c(1, 2, promo_week - 1, promo_week), ]
cat("Weekly rows for S001:\n"); print(show, row.names = FALSE)
cat("\nStore-year row for S001:\n"); print(sy[sy$store_id == "S001", ], row.names = FALSE)

# ---- how much price variation is within stores and how much between ----
lp <- log(weekly$price)
store_mean <- ave(lp, weekly$store_id)
tot <- sum((lp - mean(lp))^2)
within <- sum((lp - store_mean)^2)
cat(sprintf("\nShare of variation in log price within stores: %.1f%%  between stores: %.1f%%\n",
            100 * within / tot, 100 * (1 - within / tot)))

# ---- store fixed effects: only within-store price variation ----
weekly$lp <- log(weekly$price / 3.99)
weekly$region_w <- relevel(factor(weekly$region), ref = "West")
m_fe <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + holiday + factor(store_id),
           data = weekly)
cat(sprintf("Store fixed effects: price elasticity off display %.3f (se %.3f), on display %.3f\n",
            coef(m_fe)["lp"], sqrt(vcov(m_fe)["lp", "lp"]),
            coef(m_fe)["lp"] + coef(m_fe)["lp:display"]))

# ---- advertising varies by region and week only ----
n_adv <- nrow(unique(weekly[, c("region", "week")]))
cat("\nRows:", nrow(weekly), " distinct region-weeks carrying the advertising values:", n_adv, "\n")
weekly$li <- log(weekly$income_k / 65)
m_int <- lm(log(units) ~ lp * display + feature + log1p(ad_spend) + li + region_w + holiday,
            data = weekly)
cl <- interaction(weekly$region, weekly$week)
se_ols <- sqrt(vcov(m_int)["log1p(ad_spend)", "log1p(ad_spend)"])
se_cl  <- sqrt(vcovCL(m_int, cluster = cl)["log1p(ad_spend)", "log1p(ad_spend)"])
cat(sprintf("Advertising coefficient %.3f: usual se %.4f, se clustered by region-week %.4f\n",
            coef(m_int)["log1p(ad_spend)"], se_ols, se_cl))
