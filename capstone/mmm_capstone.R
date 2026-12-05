# Chapter 21: fit the marketing mix model, with and without seasonality.
source("mmm_functions.R")
d <- read.csv("data/larchmont_weekly.csv")
r2 <- function(p, season) 1 - sse(p, d, season) / sum((d$sales - mean(d$sales))^2)

# 1. The assistant's first model: carryover and saturation, but no season terms
f_noseason <- fit_mmm(d, season = FALSE)
cat("Model without season terms, R-squared", round(r2(f_noseason$par, FALSE), 3), "\n")
print(transform(summarize_fit(f_noseason$par, d, FALSE), per_dollar = round(per_dollar, 2),
                contribution = round(contribution)))

# 2. Seasonality and holidays added
f_full <- fit_mmm(d, season = TRUE)
cat("\nModel with season terms, R-squared", round(r2(f_full$par, TRUE), 3), "\n")
print(transform(summarize_fit(f_full$par, d, TRUE), per_dollar = round(per_dollar, 2),
                contribution = round(contribution)))
q <- unpack(f_full$par)
cat(sprintf("TV carryover %.2f; price effect %.1f per dollar; holiday %.0f\n", q$lam, q$price, q$hol))
saveRDS(list(noseason = f_noseason$par, full = f_full$par), "data/fits.rds")
