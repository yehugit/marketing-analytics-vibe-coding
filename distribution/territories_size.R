# Chapter 15: sales territory design and sales force size.
# Fictional firm; all data simulated (seed 15153).
# Run from inside the distribution folder:  Rscript territories_size.R
set.seed(15153)
dir.create("data", showWarnings = FALSE)
dir.create("figures", showWarnings = FALSE)

# ================= territories =================
# 12 x 10 grid of counties; workload = hours a month to serve the accounts in the county
u <- expand.grid(col = 1:12, row = 1:10)
u$id <- seq_len(nrow(u))
metro <- c(3, 3); metro2 <- c(10, 8)
d1 <- sqrt((u$col - metro[1])^2 + (u$row - metro[2])^2)
d2 <- sqrt((u$col - metro2[1])^2 + (u$row - metro2[2])^2)
u$hours <- round(8 + 70 * exp(-d1^2 / 6) + 45 * exp(-d2^2 / 5) + rgamma(nrow(u), 2, 0.4), 1)
u$potential <- round(u$hours * runif(nrow(u), 900, 1300))      # monthly margin potential, dollars
write.csv(u, "data/counties.csv", row.names = FALSE)
K <- 4

# neighbors: counties that share an edge
nb <- lapply(u$id, function(i) u$id[abs(u$col - u$col[i]) + abs(u$row - u$row[i]) == 1])

connected <- function(ids) {
  if (length(ids) == 0) return(TRUE)
  seen <- ids[1]; frontier <- ids[1]
  while (length(frontier)) {
    nxt <- setdiff(intersect(unlist(nb[frontier]), ids), seen)
    seen <- c(seen, nxt); frontier <- nxt
  }
  length(seen) == length(ids)
}
summ <- function(a) {
  s <- sapply(1:K, function(k) c(counties = sum(a == k), hours = sum(u$hours[a == k]),
                                 potential = sum(u$potential[a == k]) / 1e3,
                                 contiguous = connected(u$id[a == k])))
  colnames(s) <- paste0("T", 1:K); s
}

# first try: k-means on county locations (compact, ignores workload)
km <- kmeans(u[, c("col", "row")], centers = K, nstart = 25)
a0 <- km$cluster
u$block <- a0                     # stored so Python starts from the same blocks
write.csv(u, "data/counties.csv", row.names = FALSE)
cat("k-means on location only\n"); print(round(summ(a0), 0))

# balancing: move boundary counties from the heaviest territory to a lighter neighbor,
# keeping both territories contiguous, until no move narrows the workload range
a <- a0
repeat {
  load <- tapply(u$hours, factor(a, levels = 1:K), sum)
  hi <- which.max(load)
  best <- NULL; best_range <- max(load) - min(load)
  for (i in u$id[a == hi]) {
    for (k in setdiff(unique(a[nb[[i]]]), hi)) {
      b <- a; b[i] <- k
      if (!connected(u$id[b == hi])) next
      l2 <- tapply(u$hours, factor(b, levels = 1:K), sum)
      r2 <- max(l2) - min(l2)
      if (r2 < best_range - 1e-9) { best_range <- r2; best <- b }
    }
  }
  if (is.null(best)) break
  a <- best
}
cat("\nAfter balancing workload with contiguous moves\n"); print(round(summ(a), 0))
cat(sprintf("\nWorkload range: k-means %.0f hours, balanced %.0f hours (total %.0f, %.0f per rep if equal)\n",
            diff(range(tapply(u$hours, a0, sum))), diff(range(tapply(u$hours, a, sum))),
            sum(u$hours), sum(u$hours) / K))
write.csv(data.frame(id = u$id, kmeans = a0, balanced = a), "data/territories.csv", row.names = FALSE)

png("figures/fig15_5_territories.png", width = 1600, height = 700, res = 200)
par(mfrow = c(1, 2), mar = c(1, 1, 3, 1))
for (k in 1:2) {
  asg <- if (k == 1) a0 else a
  z <- matrix(asg, 12, 10)
  image(1:12, 1:10, z, col = gray.colors(K, 0.9, 0.4), axes = FALSE, xlab = "", ylab = "",
        main = if (k == 1) "Location only" else "Balanced workload")
  text(u$col, u$row, round(u$hours), cex = 0.45)
}
dev.off()

# ================= sales force size =================
set.seed(15154)
n_acc <- 300
acc <- data.frame(low = rgamma(n_acc, 3, 3 / 2500), lift = rgamma(n_acc, 2.5, 2.5 / 2000),
                  half = runif(n_acc, 2, 8))
write.csv(cbind(account = 1:n_acc, acc), "data/salesforce_accounts.csv", row.names = FALSE)
gain <- function(k, j) acc$lift[j] * k / (acc$half[j] + k)        # concave response to calls
calls_per_rep <- 80
rep_cost <- 14000                                                  # fully loaded monthly cost
max_calls <- 12
# greedy allocation is optimal for concave response: give each call to the account with the largest next gain
alloc_margin <- function(budget) {
  k <- rep(0, n_acc); total <- 0
  nextgain <- gain(1, 1:n_acc) - gain(0, 1:n_acc)
  for (c in seq_len(budget)) {
    j <- which.max(nextgain); if (nextgain[j] <= 0) break
    total <- total + nextgain[j]; k[j] <- k[j] + 1
    nextgain[j] <- if (k[j] >= max_calls) -Inf else gain(k[j] + 1, j) - gain(k[j], j)
  }
  total
}
size <- data.frame(reps = 0:24)
size$margin_from_calls <- sapply(size$reps * calls_per_rep, alloc_margin)
size$marginal_rep <- c(NA, diff(size$margin_from_calls))
size$average_per_rep <- ifelse(size$reps > 0, size$margin_from_calls / size$reps, NA)
size$profit <- size$margin_from_calls - rep_cost * size$reps
cat("\nSales force size (monthly, dollars)\n")
print(transform(size, margin_from_calls = round(margin_from_calls), marginal_rep = round(marginal_rep),
                average_per_rep = round(average_per_rep), profit = round(profit)), row.names = FALSE)
best_marg <- size$reps[which.max(size$profit)]
best_avg <- max(size$reps[!is.na(size$average_per_rep) & size$average_per_rep > rep_cost])
cat(sprintf("\nBest size by marginal rule: %d reps (profit $%s). Hiring while average > cost: %d reps (profit $%s)\n",
            best_marg, format(round(max(size$profit)), big.mark = ","),
            best_avg, format(round(size$profit[size$reps == best_avg]), big.mark = ",")))
write.csv(size, "data/salesforce_size.csv", row.names = FALSE)
