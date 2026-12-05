# Chapter 21: how stable are the channel estimates? A residual bootstrap of the season model.
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv")
geo <- read.csv("data/geo_experiments.csv")
fits <- readRDS("data/fits.rds")
p_full <- fits$full

# ---- 1. Residual bootstrap of the season model ----------------------------
set.seed(2123)
fitted_sales <- predict_mmm(p_full, d)
res <- d$sales - fitted_sales
B <- 100
boot <- matrix(NA, B, 4, dimnames = list(NULL, c("tv", "search", "social", "display")))
b <- bounds(d)
for (i in 1:B) {
  db <- d; db$sales <- fitted_sales + sample(res, replace = TRUE)
  f <- optim(p_full, function(p) sse(p, db) / (2 * 35^2), method = "L-BFGS-B",
             lower = b$lower, upper = b$upper, control = list(maxit = 3000))
  boot[i, ] <- summarize_fit(f$par, db)$per_dollar
}
spend <- c(sum(d$social), sum(d$display))
sum_sd <- (boot[, "social"] * spend[1] + boot[, "display"] * spend[2]) / sum(spend)
qs <- function(x) round(quantile(x, c(0.05, 0.5, 0.95)), 2)
cat("Sales per dollar across 100 bootstrap refits (5th, 50th, 95th percentiles)\n")
print(rbind(tv = qs(boot[, "tv"]), search = qs(boot[, "search"]), social = qs(boot[, "social"]),
            display = qs(boot[, "display"]), social_plus_display = qs(sum_sd)))
cat(sprintf("Correlation of social and display estimates across refits: %.2f\n",
            cor(boot[, "social"], boot[, "display"])))
saveRDS(boot, "data/bootstrap.rds")

