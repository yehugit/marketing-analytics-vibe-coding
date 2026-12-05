# Regenerate the random k-means blocks and the 300 sales-force accounts exactly as
# territories_size.R does, and store them as data (no other data changed).
set.seed(15153)
u <- expand.grid(col = 1:12, row = 1:10)
u$id <- seq_len(nrow(u))
metro <- c(3, 3); metro2 <- c(10, 8)
d1 <- sqrt((u$col - metro[1])^2 + (u$row - metro[2])^2)
d2 <- sqrt((u$col - metro2[1])^2 + (u$row - metro2[2])^2)
u$hours <- round(8 + 70 * exp(-d1^2 / 6) + 45 * exp(-d2^2 / 5) + rgamma(nrow(u), 2, 0.4), 1)
u$potential <- round(u$hours * runif(nrow(u), 900, 1300))
cty <- read.csv("data/counties.csv")
stopifnot(isTRUE(all.equal(cty$hours, u$hours)), isTRUE(all.equal(cty$potential, u$potential)))
km <- kmeans(u[, c("col", "row")], centers = 4, nstart = 25)
old <- read.csv("data/territories.csv")
stopifnot(all(km$cluster == old$kmeans))
cty$block <- km$cluster
write.csv(cty, "data/counties.csv", row.names = FALSE)
set.seed(15154)
n_acc <- 300
acc <- data.frame(account = 1:n_acc, low = rgamma(n_acc, 3, 3 / 2500), lift = rgamma(n_acc, 2.5, 2.5 / 2000),
                  half = runif(n_acc, 2, 8))
write.csv(acc, "data/salesforce_accounts.csv", row.names = FALSE)
cat("ok\n")
