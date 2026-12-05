# Chapter 7 simulation: household purchase panel for the eight Fernhollow brands.
# Switching between brands depends on brand size and on closeness on the true map.
# Seed 7071. Writes data/purchases.csv and data/brand_shares.csv. Plain ASCII only.
set.seed(7071)
truth  <- read.csv("data/true_positions.csv")
brands <- truth$brand
share  <- c(Larkspring = 0.34, Tidewick = 0.26, Fennoway = 0.03, Halcyra = 0.14,
            Marrowbay = 0.10, Coralith = 0.03, Silvane = 0.08, Quenby = 0.02)[brands]
P  <- as.matrix(truth[, c("wholesome", "premium")])
D  <- as.matrix(dist(P)); dimnames(D) <- list(brands, brands)
theta  <- 0.9    # how fast switching falls with distance on the map
p_stay <- 0.50   # chance of buying the same brand again
W <- outer(rep(1, 8), share) * exp(-theta * D); diag(W) <- 0
W <- W / rowSums(W)

n_hh <- 20000; n_trips <- 10
rows <- vector("list", n_hh)
for (h in 1:n_hh) {
  b <- sample(8, 1, prob = share)
  seq_b <- integer(n_trips); seq_b[1] <- b
  for (t in 2:n_trips) {
    if (runif(1) < p_stay) seq_b[t] <- seq_b[t - 1]
    else seq_b[t] <- sample(8, 1, prob = W[seq_b[t - 1], ])
  }
  rows[[h]] <- data.frame(household_id = h, trip = 1:n_trips, brand = brands[seq_b])
}
purchases <- do.call(rbind, rows)
write.csv(purchases, "data/purchases.csv", row.names = FALSE)
write.csv(data.frame(brand = brands, true_share = as.numeric(share)),
          "data/brand_shares.csv", row.names = FALSE)
cat("purchases:", nrow(purchases), "rows\n")
