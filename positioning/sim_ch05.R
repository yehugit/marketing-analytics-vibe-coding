# Chapter 7 simulation: perceptions of eight fictional sparkling water brands
# Fernhollow Beverages positioning study. Seed 5051.
# Writes data/ratings.csv, data/dissimilarity.csv, data/preferences.csv
# True brand positions are written to data/true_positions.csv (public: the worked example states them)

set.seed(5051)

brands <- c("Larkspring", "Tidewick", "Fennoway", "Halcyra",
            "Marrowbay", "Coralith", "Silvane", "Quenby")

# True two-dimensional positions: dim1 = wholesome vs indulgent,
# dim2 = premium vs everyday value
true_pos <- data.frame(
  brand = brands,
  wholesome = c( 1.4,  1.1, -1.3, -1.2,  0.3,  0.6, -0.4,  1.6),
  premium   = c( 1.2, -0.9,  1.0, -1.1,  0.2,  1.5, -0.5, -0.2)
)

# Attribute loadings on the two true dimensions (rated 1 to 7)
attrs <- c("natural", "low_sugar", "healthy", "sweet",
           "bold_flavor", "fun", "premium_feel", "good_value")
load_w <- c( 0.9,  1.0,  0.9, -0.9, -0.7, -0.6,  0.1,  0.0)
load_p <- c( 0.2,  0.0,  0.1,  0.0,  0.3, -0.2,  1.0, -0.9)

# Carbonation strength, rated on a 0 to 100 slider; unrelated to the two dimensions
true_fizz <- c(30, 80, 45, 70, 90, 25, 60, 50)

n_resp <- 300
resp_bias <- rnorm(n_resp, 0, 0.5)
segment <- ifelse(runif(n_resp) < 0.55, "health", "taste")

rows <- list()
k <- 0
for (i in 1:n_resp) {
  for (b in 1:8) {
    k <- k + 1
    z <- c(true_pos$wholesome[b], true_pos$premium[b])
    r <- 4 + load_w * z[1] + load_p * z[2] + resp_bias[i] + rnorm(8, 0, 1)
    r <- pmin(7, pmax(1, round(r)))
    fz <- round(min(100, max(0, true_fizz[b] + rnorm(1, 0, 18))))
    rows[[k]] <- data.frame(respondent_id = i, brand = brands[b],
                            t(setNames(r, attrs)), fizz = fz)
  }
}
ratings <- do.call(rbind, rows)

# Overall dissimilarity judgments, 1 (very similar) to 9 (very different)
pairs <- t(combn(8, 2))
drows <- list()
k <- 0
for (i in 1:n_resp) {
  for (p in 1:nrow(pairs)) {
    a <- pairs[p, 1]; b <- pairs[p, 2]
    d <- sqrt((true_pos$wholesome[a] - true_pos$wholesome[b])^2 +
              (true_pos$premium[a] - true_pos$premium[b])^2)
    v <- pmin(9, pmax(1, round(1 + 2 * d + rnorm(1, 0, 1))))
    k <- k + 1
    drows[[k]] <- data.frame(respondent_id = i, brand_a = brands[a],
                             brand_b = brands[b], dissimilarity = v)
  }
}
dissim <- do.call(rbind, drows)

# Preferences, 1 to 10, from segment ideal points
ideal <- list(health = c(1.5, 0.2), taste = c(-1.0, 0.9))
prows <- list()
k <- 0
for (i in 1:n_resp) {
  ip <- ideal[[segment[i]]]
  for (b in 1:8) {
    d2 <- (true_pos$wholesome[b] - ip[1])^2 + (true_pos$premium[b] - ip[2])^2
    v <- pmin(10, pmax(1, round(9 - 1.2 * d2 + rnorm(1, 0, 1))))
    k <- k + 1
    prows[[k]] <- data.frame(respondent_id = i, segment = segment[i],
                             brand = brands[b], preference = v)
  }
}
prefs <- do.call(rbind, prows)

dir.create("data", showWarnings = FALSE)
write.csv(ratings, "data/ratings.csv", row.names = FALSE)
write.csv(dissim, "data/dissimilarity.csv", row.names = FALSE)
write.csv(prefs, "data/preferences.csv", row.names = FALSE)

dir.create("data", showWarnings = FALSE, recursive = TRUE)
write.csv(cbind(true_pos, fizz = true_fizz), "data/true_positions.csv",
          row.names = FALSE)
cat("ratings:", nrow(ratings), "rows; dissimilarity:", nrow(dissim),
    "rows; preferences:", nrow(prefs), "rows\n")
cat("segment shares:", round(prop.table(table(segment)), 3), "\n")
