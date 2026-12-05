# Chapter 7 analysis: perceptual maps for Fernhollow Beverages
# Run sim_ch05.R first. Plain ASCII only.
suppressPackageStartupMessages({library(dplyr); library(ggplot2); library(MASS)})
options(width = 90)

ratings <- read.csv("data/ratings.csv")
dissim  <- read.csv("data/dissimilarity.csv")
prefs   <- read.csv("data/preferences.csv")
truth   <- read.csv("data/true_positions.csv")

cols9 <- c("natural", "low_sugar", "healthy", "sweet", "bold_flavor", "fun",
           "premium_feel", "good_value", "fizz")

cat("\n=== Column spreads ===\n")
print(round(sapply(ratings[cols9], sd), 2))

# Brand-level perceptual map: average each attribute by brand first
brand_means <- ratings %>% group_by(brand) %>%
  summarise(across(all_of(cols9), mean)) %>% as.data.frame()
rownames(brand_means) <- brand_means$brand
X <- as.matrix(brand_means[, cols9])
cat("\n=== Brand means ===\n")
print(round(X, 2))
cat("\nSpread of brand means (sd across brands)\n")
print(round(apply(X, 2, sd), 2))

# ---- A. The first map: principal components on unscaled brand means ----
pca_raw <- prcomp(X)
cat("\n=== A. Unscaled PCA: variance explained ===\n")
print(round(summary(pca_raw)$importance[, 1:3], 3))
cat("\nLoadings, first two components (unscaled)\n")
print(round(pca_raw$rotation[, 1:2], 2))
scores_raw <- data.frame(brand = rownames(X), pca_raw$x[, 1:2])
cat("\nBrand positions (unscaled map)\n")
print(scores_raw[order(scores_raw$PC1), ], digits = 3, row.names = FALSE)

# ---- B. Standardized brand means ----
pca <- prcomp(X, scale. = TRUE)
cat("\n=== B. Standardized PCA: variance explained ===\n")
print(round(summary(pca)$importance[, 1:4], 3))
cat("\nLoadings, first three components (standardized)\n")
print(round(pca$rotation[, 1:3], 2))
scores <- data.frame(brand = rownames(X), pca$x[, 1:2])
m <- merge(scores, truth, by = "brand")
cat("\nBrand positions (standardized map) and true positions\n")
print(m[order(m$PC1), c("brand", "PC1", "PC2", "wholesome", "premium")], digits = 3, row.names = FALSE)
cat("\nCorrelations of map axes with true dimensions\n")
print(round(cor(m[, c("PC1", "PC2")], m[, c("wholesome", "premium")]), 3))
mr <- merge(scores_raw, truth, by = "brand")
cat("\nCorrelation of unscaled map axes with true dimensions and fizz\n")
print(round(cor(mr[, c("PC1", "PC2")], mr[, c("wholesome", "premium", "fizz")]), 3))

# Variant: standardized map without the fizz slider
cols8 <- setdiff(cols9, "fizz")
pca8 <- prcomp(X[, cols8], scale. = TRUE)
cat("\nStandardized PCA without fizz: variance explained\n")
print(round(summary(pca8)$importance[, 1:3], 3))
cat("Loadings, first two components (without fizz)\n")
print(round(pca8$rotation[, 1:2], 2))
m8 <- merge(data.frame(brand = rownames(X), pca8$x[, 1:2]), truth, by = "brand")
cat("Correlations with true dimensions (without fizz)\n")
print(round(cor(m8[, c("PC1", "PC2")], m8[, c("wholesome", "premium")]), 3))
cat("Correlation of brand fizz with true premium across the 8 brands:",
    round(cor(truth$fizz, truth$premium), 3), "\n")

# Does fizz matter to anyone? Brand mean preference versus brand mean fizz
pf <- prefs %>% group_by(brand) %>% summarise(pref = mean(preference))
pf <- merge(pf, brand_means[, c("brand", "fizz")])
cat("\nCorrelation of brand mean preference with brand mean fizz:",
    round(cor(pf$pref, pf$fizz), 3), "\n")
pseg <- prefs %>% group_by(segment, brand) %>% summarise(pref = mean(preference), .groups = "drop")
for (s in c("health", "taste")) {
  q <- merge(pseg[pseg$segment == s, ], brand_means[, c("brand", "fizz")])
  cat("  segment", s, ":", round(cor(q$pref, q$fizz), 3), "\n")
}

# ---- C. Multidimensional scaling of overall dissimilarity ----
D <- dissim %>% group_by(brand_a, brand_b) %>%
  summarise(d = mean(dissimilarity), .groups = "drop")
brands <- truth$brand
Dm <- matrix(0, 8, 8, dimnames = list(brands, brands))
for (r in seq_len(nrow(D))) {
  Dm[D$brand_a[r], D$brand_b[r]] <- D$d[r]
  Dm[D$brand_b[r], D$brand_a[r]] <- D$d[r]
}
cat("\n=== C. Mean dissimilarity matrix ===\n")
print(round(Dm, 1))
cmd <- cmdscale(as.dist(Dm), k = 2, eig = TRUE)
cat("\nClassical MDS goodness of fit:", round(cmd$GOF, 3), "\n")
cat("Classical MDS coordinates\n")
print(round(cmd$points, 2))
iso <- isoMDS(as.dist(Dm), k = 2, trace = FALSE)
cat("Nonmetric MDS stress (percent):", round(iso$stress, 2), "\n")
true_d <- dist(truth[match(brands, truth$brand), c("wholesome", "premium")])
cat("Correlation of map distances with true distances:\n")
cat("  classical MDS   ", round(cor(dist(cmd$points), true_d), 3), "\n")
cat("  nonmetric MDS   ", round(cor(dist(iso$points), true_d), 3), "\n")
pc_pts <- as.matrix(m[match(brands, m$brand), c("PC1", "PC2")])
cat("  standardized PCA", round(cor(dist(pc_pts), true_d), 3), "\n")
p8_pts <- as.matrix(m8[match(brands, m8$brand), c("PC1", "PC2")])
cat("  standardized PCA without fizz", round(cor(dist(p8_pts), true_d), 3), "\n")
raw_pts <- as.matrix(mr[match(brands, mr$brand), c("PC1", "PC2")])
cat("  unscaled PCA    ", round(cor(dist(raw_pts), true_d), 3), "\n")

# ---- D. Preferences: pooled vector and segment ideal points ----
pm <- prefs %>% group_by(segment, brand) %>% summarise(pref = mean(preference), .groups = "drop")
pall <- prefs %>% group_by(brand) %>% summarise(pref = mean(preference))
cat("\n=== D. Mean preference by segment ===\n")
print(as.data.frame(tidyr::pivot_wider(pm, names_from = segment, values_from = pref) %>%
  left_join(pall, by = "brand") %>% rename(all = pref)), digits = 3)
xy <- m[, c("brand", "PC1", "PC2")]
pooled <- lm(pref ~ PC1 + PC2, data = merge(pall, xy))
cat("\nPooled preference vector (coefficients on map axes)\n")
print(round(coef(pooled), 3))
cat("Pooled R-squared:", round(summary(pooled)$r.squared, 3), "\n")
for (s in c("health", "taste")) {
  dd <- merge(pm[pm$segment == s, ], xy)
  f <- lm(pref ~ PC1 + PC2 + I(PC1^2 + PC2^2), data = dd)
  cf <- coef(f)
  ip <- -cf[2:3] / (2 * cf[4])
  cat("\nSegment", s, ": R-squared", round(summary(f)$r.squared, 3),
      "; ideal point on map (PC1, PC2) =", round(ip, 2), "\n")
}
cat("\nShare of respondents by segment\n")
print(round(prop.table(table(prefs$segment[!duplicated(prefs$respondent_id)])), 3))

# ---- Figures ----
dir.create("figures", showWarnings = FALSE)
p1 <- ggplot(scores_raw, aes(PC1, PC2, label = brand)) + geom_point() +
  geom_text(vjust = -0.8, size = 3) + theme_minimal() +
  labs(title = "Map from unscaled ratings", x = "Component 1", y = "Component 2")
ggsave("figures/fig7_1_unscaled_map_r.png", p1, width = 6, height = 4.5, dpi = 300)
ld <- data.frame(attr = cols9, pca$rotation[, 1:2] * 3)
p2 <- ggplot(m, aes(PC1, PC2)) + geom_point() +
  geom_text(aes(label = brand), vjust = -0.8, size = 3) +
  geom_segment(data = ld, aes(x = 0, y = 0, xend = PC1, yend = PC2),
               arrow = arrow(length = unit(0.15, "cm")), color = "grey40") +
  geom_text(data = ld, aes(x = PC1 * 1.1, y = PC2 * 1.1, label = attr),
            size = 2.6, color = "grey30") +
  theme_minimal() + labs(title = "Map from standardized ratings",
                         x = "Component 1", y = "Component 2")
ggsave("figures/fig7_2_standardized_map_r.png", p2, width = 6.5, height = 5, dpi = 300)

# ---- C2. Naming the MDS axes: correlate coordinates with attribute means ----
cmd_pts <- cmd$points[rownames(X), ]
cat("\n=== Correlation of classical MDS coordinates with brand attribute means ===\n")
print(round(cor(X, cmd_pts), 2))

# ---- Judgment sweep: units and shapes behind the maps ----
local({
  r <- read.csv("data/ratings.csv")
  cat("ratings rows:", nrow(r), " rows per brand:", unique(table(r$brand)), "\n")
  print(head(r[r$brand == "Tidewick", ], 3))
  cat("SD of each attribute across all 2,400 rows:\n"); print(round(sapply(r[, 3:11], sd), 3))
  d <- read.csv("data/dissimilarity.csv")
  brands <- c("Larkspring","Tidewick","Fennoway","Halcyra","Marrowbay","Coralith","Silvane","Quenby")
  m <- aggregate(dissimilarity ~ brand_a + brand_b, data = d, FUN = mean)
  U <- matrix(0, 8, 8, dimnames = list(brands, brands))
  for (i in seq_len(nrow(m))) U[m$brand_a[i], m$brand_b[i]] <- m$dissimilarity[i]
  Dm <- U + t(U)
  cat("judgments per pair:", unique(table(paste(d$brand_a, d$brand_b))), "\n")
  cat("symmetric:", isSymmetric(Dm), " zero diagonal:", all(diag(Dm) == 0), "\n")
  cat("Upper half only: as.dist() sees", sum(as.vector(as.dist(U)) != 0), "nonzero distances\n")
  print(suppressWarnings(cmdscale(as.dist(U), k = 2)))
  p <- read.csv("data/purchases.csv")
  print(p[p$household_id == 1, ])
  cat("transitions:", nrow(p) - length(unique(p$household_id)), "\n")
})
