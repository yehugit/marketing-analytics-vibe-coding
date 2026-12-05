# Chapter 15 exercise: a single response curve pooled over all ten accounts
# Run from inside this folder: Rscript pooled_curve.R
source("ch09_functions.R")
hist <- read.csv("data/call_history.csv")
st <- list(low = min(hist$margin), high = max(hist$margin), shape = 1.5, half = 5)
fit <- nls(margin ~ resp(calls, low, high, shape, half), data = hist, start = st,
           algorithm = "port", lower = c(0, 0, 0.3, 0.05), upper = c(1e6, 1e6, 5, 500))
print(round(coef(fit), 2))
pred <- predict(fit, newdata = data.frame(calls = 0:8))
cat("pooled predicted margin at 0..8 calls:", round(pred), "\n")
cat("pooled marginal value of calls 1..8:", round(diff(pred)), "\n")
cat("sd of margin across accounts at 0 calls:", round(sd(hist$margin[hist$calls == 0])), "\n")
