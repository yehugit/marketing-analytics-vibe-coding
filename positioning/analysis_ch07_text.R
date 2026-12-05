# Chapter 7: a perceptual map from review text with latent semantic analysis.
# Run sim_ch07_reviews.R first. Plain ASCII only.
options(width = 100)
reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/true_positions.csv")
brands  <- truth$brand
true_d  <- dist(truth[, c("wholesome", "premium")])

# Document-term matrix: one row per review, one column per word
tok   <- strsplit(reviews$text, " ")
vocab <- sort(unique(unlist(tok)))
DTM <- t(sapply(tok, function(w) table(factor(w, vocab))))
cat("Reviews x words:", dim(DTM), "\n")
cat("Reviews per brand:\n"); print(table(factor(reviews$brand, brands)))
cat("Mean review length by brand:\n")
print(round(tapply(rowSums(DTM), factor(reviews$brand, brands), mean), 1))
df_share <- colMeans(DTM > 0)
cat("\nShare of reviews containing each word (top 8):\n")
print(round(sort(df_share, decreasing = TRUE)[1:8], 2))

brand_map <- function(V) {   # average review vectors by brand
  M <- apply(V, 2, function(x) tapply(x, factor(reviews$brand, brands), mean))
  M[brands, , drop = FALSE]
}
lsa <- function(A, k = 2) { s <- svd(A, nu = k, nv = k); list(u = s$u %*% diag(s$d[1:k]), v = s$v, d = s$d) }

# ---- First map: raw word counts ----
raw <- lsa(DTM)
Mraw <- brand_map(raw$u)
cat("\n=== Raw counts ===\n")
cat("Top words on dimension 1:", vocab[order(-abs(raw$v[, 1]))[1:6]], "\n")
cat("Correlation of map distances with true distances:", round(cor(dist(Mraw), true_d), 3), "\n")
len_b <- tapply(rowSums(DTM), factor(reviews$brand, brands), mean)[brands]
cat("Correlation of brand dimension-1 position with mean review length:",
    round(cor(Mraw[, 1], len_b), 3), "\n")
cat("Brand positions:\n"); print(round(Mraw, 2))

# Variant: raw counts, centered (centering alone does not fix length)
rc <- lsa(scale(DTM, scale = FALSE))
cat("Raw counts, centered: correlation with true distances:",
    round(cor(dist(brand_map(rc$u)), true_d), 3), "\n")

# ---- Second map: tf-idf weighting, length normalization, centering ----
idf <- log(nrow(DTM) / colSums(DTM > 0))
TF  <- sweep(DTM, 2, idf, "*")
TF  <- TF / sqrt(rowSums(TF^2))
cat("\nidf of generic words:\n"); print(round(idf[c("sparkling", "water", "drink", "taste")], 3))
cat("idf of descriptive words:\n"); print(round(idf[c("natural", "sweet", "luxury", "cheap")], 3))
TFc <- scale(TF, scale = FALSE)          # center: remove the average review
tl <- lsa(TFc)
Mtf <- brand_map(tl$u)
cat("\n=== tf-idf, normalized, centered ===\n")
cat("Top words on dimension 1:", vocab[order(-abs(tl$v[, 1]))[1:6]], "\n")
cat("Top words on dimension 2:", vocab[order(-abs(tl$v[, 2]))[1:6]], "\n")
cat("Correlation of map distances with true distances:", round(cor(dist(Mtf), true_d), 3), "\n")
cat("Correlation of brand dimension-1 position with mean review length:",
    round(cor(Mtf[, 1], len_b), 3), "\n")
m <- cbind(Mtf, truth[, c("wholesome", "premium")])
cat("Correlations of map axes with true dimensions:\n")
print(round(cor(Mtf, truth[, c("wholesome", "premium")]), 3))
cat("Brand positions:\n"); print(round(Mtf, 3))

# Comparison with the survey map: standardized PCA of attribute ratings
ratings <- read.csv("data/ratings.csv")
cols8 <- c("natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun", "premium_feel", "good_value")
X <- aggregate(ratings[cols8], list(brand = ratings$brand), mean)
X <- X[match(brands, X$brand), ]
pc <- prcomp(X[, cols8], scale. = TRUE)$x[, 1:2]
cat("\nCorrelation of text-map distances with survey-map distances:",
    round(cor(dist(Mtf), dist(pc)), 3), "\n")

dir.create("figures", showWarnings = FALSE)
png("figures/fig7_4_text_maps_r.png", width = 2400, height = 1100, res = 300)
par(mfrow = c(1, 2), mar = c(3, 3, 2, 1))
plot(Mraw, type = "n", main = "Raw word counts", xlab = "", ylab = "", cex.main = 0.9); text(Mraw, brands, cex = 0.7)
plot(Mtf, type = "n", main = "tf-idf, normalized, centered", xlab = "", ylab = "", cex.main = 0.9); text(Mtf, brands, cex = 0.7)
dev.off()
