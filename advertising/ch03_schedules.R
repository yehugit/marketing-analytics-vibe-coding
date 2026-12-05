# Chapter 3: compare three schedules that spend the same $20 million over 20 weeks
adstock <- function(spend, lambda) {
  stock <- numeric(length(spend))
  stock[1] <- spend[1]
  for (t in 2:length(spend)) stock[t] <- spend[t] + lambda * stock[t - 1]
  stock
}

weeks <- 1:20
schedules <- data.frame(
  blitz   = ifelse(weeks <= 5, 4, 0),
  pulsing = ifelse(weeks %in% c(1, 5, 9, 13, 17), 4, 0),
  even    = rep(1, 20))

summarize_schedules <- function(lambda, threshold = 1.5) {
  stock <- sapply(schedules, adstock, lambda = lambda)
  rbind(total_spend   = colSums(schedules),
        total_adstock = colSums(stock),
        peak          = apply(stock, 2, max),
        week_20       = stock[20, ],
        weeks_above   = colSums(stock >= threshold),
        still_to_come = stock[20, ] * lambda / (1 - lambda))
}
cat("Carryover rate 0.5\n"); print(round(summarize_schedules(0.5), 2))
cat("\nCarryover rate 0.9\n"); print(round(summarize_schedules(0.9), 2))

stock <- sapply(schedules, adstock, lambda = 0.5)
png("figures/fig3_schedules.png", width = 1800, height = 1100, res = 300)
par(mar = c(4, 4.5, 1, 1))
matplot(weeks, stock, type = "l", lty = c(1, 2, 3), lwd = 2, col = "black",
        xlab = "Week", ylab = "Ad stock ($ million)")
legend("topright", c("Blitz", "Pulsing", "Even"), lty = c(1, 2, 3), lwd = 2, bty = "n")
dev.off()
