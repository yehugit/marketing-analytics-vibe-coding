# analysis_forecast.R
# Chapter 5: forecasting Linden Hill's weekly sales, and the random cross-validation trap.
# Run from inside the prediction folder.
suppressMessages({library(dplyr); library(ranger); library(forecast); library(ggplot2)})
wk <- read.csv("data/weekly_sales.csv")
wk$lag1  <- dplyr::lag(wk$sales, 1)
wk$lag52 <- dplyr::lag(wk$sales, 52)
mape <- function(a, f) 100 * mean(abs(a - f) / a)

## 1. The assistant's random forest, judged by random 5-fold cross-validation
d <- wk[!is.na(wk$lag52), ]                         # weeks 53 to 208
feats <- sales ~ week + week_of_year + lag1 + lag52
set.seed(51)
fold <- sample(rep(1:5, length.out = nrow(d)))
cv_pred <- numeric(nrow(d))
for (k in 1:5) {
  f <- ranger(feats, data = d[fold != k, ], num.trees = 500, seed = k)
  cv_pred[fold == k] <- predict(f, d[fold == k, ])$predictions
}
cat(sprintf("Random 5-fold CV error of the forest: %.2f%%\n", mape(d$sales, cv_pred)))

## 2. The honest test: train on weeks before 2025, forecast 2025 week by week
train <- d[d$week <= 156, ]; hold <- wk[wk$week > 156, ]
rf <- ranger(feats, data = train, num.trees = 500, seed = 9)
# Recursive forecast: lag1 must come from the forecast itself, not from actual sales.
fc_rf <- numeric(52); prev <- wk$sales[156]
for (i in 1:52) {
  row <- hold[i, ]; row$lag1 <- prev
  fc_rf[i] <- predict(rf, row)$predictions; prev <- fc_rf[i]
}
cat(sprintf("Forest, trained through 2024, forecasting 2025: %.2f%%\n", mape(hold$sales, fc_rf)))
cat(sprintf("  average forecast %.0f vs average actual %.0f\n", mean(fc_rf), mean(hold$sales)))

## 3. Rolling-origin evaluation of the forest (expanding window, one step ahead)
roll <- sapply(157:208, function(t) {
  f <- ranger(feats, data = d[d$week < t, ], num.trees = 300, seed = t)
  predict(f, wk[wk$week == t, ])$predictions
})
cat(sprintf("Forest, rolling-origin one-week-ahead error in 2025: %.2f%%\n", mape(hold$sales, roll)))

## 4. Time-series methods, trained through 2024, forecast 2025
y_tr <- ts(wk$sales[wk$week <= 156], frequency = 52)
snaive_fc <- as.numeric(snaive(y_tr, h = 52)$mean)
K <- 4
xreg_tr <- cbind(fourier(y_tr, K = K), hol47 = wk$week_of_year[1:156] == 47,
                 hol51 = wk$week_of_year[1:156] == 51, hol52 = wk$week_of_year[1:156] == 52)
reg <- tslm(log(y_tr) ~ trend + xreg_tr)
xreg_h <- cbind(fourier(y_tr, K = K, h = 52), hol47 = hold$week_of_year == 47,
                hol51 = hold$week_of_year == 51, hol52 = hold$week_of_year == 52)
colnames(xreg_h) <- colnames(xreg_tr)
reg_fc <- exp(as.numeric(forecast(reg, newdata = data.frame(xreg_tr = I(xreg_h)))$mean))
ets_fc <- as.numeric(forecast(stlf(y_tr, h = 52, method = "ets"))$mean)
cat("\n-- Forecasting 2025 from data through 2024 (error in percent)\n")
res <- data.frame(method = c("Seasonal naive (same week last year)", "Trend + seasonal regression",
                             "Seasonal decomposition + exponential smoothing", "Random forest (recursive)"),
                  mape = c(mape(hold$sales, snaive_fc), mape(hold$sales, reg_fc),
                           mape(hold$sales, ets_fc), mape(hold$sales, fc_rf)))
res$mape <- round(res$mape, 2); print(res)

## 5. Refit on all four years
y_all <- ts(wk$sales, frequency = 52)
xreg_all <- cbind(fourier(y_all, K = K), hol47 = wk$week_of_year == 47,
                  hol51 = wk$week_of_year == 51, hol52 = wk$week_of_year == 52)
reg_all <- tslm(log(y_all) ~ trend + xreg_all)
cat(sprintf("trend coefficient per week %.5f (annual growth %.1f%%; true 6.0%%)\n",
            coef(reg_all)["trend"], 100 * (exp(52 * coef(reg_all)["trend"]) - 1)))

png("figures/fig5_4_forecast.png", width = 1800, height = 1000, res = 220)
plot_df <- rbind(data.frame(week = wk$week, value = wk$sales, series = "Actual"),
                 data.frame(week = 157:208, value = fc_rf, series = "Forest forecast"),
                 data.frame(week = 157:208, value = reg_fc, series = "Regression forecast"))
print(ggplot(plot_df, aes(week, value / 1e6, linetype = series)) + geom_line() +
        labs(x = "Week (1 = first week of 2022)", y = "Sales ($ millions)", linetype = NULL) + theme_minimal())
invisible(dev.off())
write.csv(data.frame(week = 157:208, actual = hold$sales, forest = round(fc_rf), regression = round(reg_fc),
                     ets = round(ets_fc), snaive = snaive_fc), "data/forecasts_2025.csv", row.names = FALSE)
