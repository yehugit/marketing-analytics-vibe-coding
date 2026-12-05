# Chapter 21: results of two geographic experiments Larchmont ran in 2025
# (simulated). Each turned a channel off in a random half of 40 markets for
# 8 weeks; the estimate is the national incremental sales per week, in $ thousands,
# from the channel at its average spending level, with a standard error.
set.seed(2122)
truth <- read.csv("data/truth_params.csv")
tp <- setNames(truth$value, truth$param)
d <- read.csv("data/larchmont_weekly.csv")
hill <- function(x, K) x / (x + K)
true_search <- tp["b_search"] * hill(mean(d$search), tp["K_search"])
true_social <- tp["b_social"] * hill(mean(d$social), tp["K_social"])
geo <- data.frame(row.names = NULL, channel = c("search", "social"),
                  avg_weekly_spend = round(c(mean(d$search), mean(d$social)), 1),
                  estimate = round(c(true_search, true_social) + rnorm(2, 0, c(7, 12)), 1),
                  std_error = c(7, 12))
write.csv(geo, "data/geo_experiments.csv", row.names = FALSE)
print(geo)
cat(sprintf("(simulation truth) true values: search %.1f, social %.1f\n", true_search, true_social))
