# Chapter 13: the ad stock recursion assumes rows are consecutive weeks in date order.
# Run from this folder: Rscript adstock_order_check.R
mossgrove <- read.csv("data/mossgrove_weekly.csv")
w <- as.Date(mossgrove$week)
cat("rows:", nrow(mossgrove), " in date order:", !is.unsorted(w),
    " all gaps 7 days:", all(diff(w) == 7), "\n")
adstock <- function(spend, lambda) {
  stock <- numeric(length(spend)); stock[1] <- spend[1]
  for (t in 2:length(spend)) stock[t] <- spend[t] + lambda * stock[t - 1]
  stock
}
fit_grid <- function(data) {
  grid <- seq(0, 0.95, by = 0.01)
  sse <- sapply(grid, function(l) { data$adstock <- adstock(data$spend, l)
    sum(resid(lm(sales ~ adstock + holiday, data = data))^2) })
  best <- grid[which.min(sse)]; data$adstock <- adstock(data$spend, best)
  b <- coef(lm(sales ~ adstock + holiday, data = data))["adstock"]
  per <- b / (1 - best)
  round(c(lambda = best, beta = unname(b), sales_per_dollar = unname(per), roi = unname(per * 0.35 - 1)), 3)
}
newest_first <- mossgrove[rev(seq_len(nrow(mossgrove))), ]
print(rbind(date_order = fit_grid(mossgrove), newest_first = fit_grid(newest_first)))
