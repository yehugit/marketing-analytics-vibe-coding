# Chapter 6, "Same Analysis in R": the R translation of the Python main analysis
# (python/ch06_main.py). Run from the segmentation folder after python/ch06_main.py,
# which writes data/py_kmeans_labels.csv. Ferncastle Outfitters, fictional, simulated.
# Blocks 1 to 3 are the code shown in the chapter (data paths prefixed with data/).
options(width = 100)

# ---- 1. k-means on log spending, scaled, four clusters, 25 starts ----
library(mclust)
customers <- read.csv("data/ferncastle_customers.csv")
truth <- read.csv("data/ferncastle_true_segments.csv")
X <- customers[, c("annual_spend", "orders", "share_footwear",
                   "share_camping", "share_holiday", "age")]
X$annual_spend <- log(X$annual_spend)
Z <- scale(X)
set.seed(42)
km <- kmeans(Z, centers = 4, nstart = 25)
print(table(cluster = km$cluster))
cat("Within-cluster sum of squares:", round(km$tot.withinss, 1), "\n")
cat("ARI vs truth:", round(adjustedRandIndex(km$cluster, truth$true_segment), 3), "\n")

# ---- 2. Compare with the Python clusters ----
py <- read.csv("data/py_kmeans_labels.csv")
cat("Same cluster number (Python number + 1):",
    round(mean(km$cluster == py$py_cluster + 1), 3), "\n")
cat("ARI between R and Python clusters:", adjustedRandIndex(km$cluster, py$py_cluster), "\n")
print(table(r_cluster = km$cluster, py_cluster = py$py_cluster))

# ---- 3. Gaussian mixtures with mclust ----
fit <- Mclust(Z, G = 1:8, verbose = FALSE)
cat("Best BIC for each number of segments (higher is better):\n")
print(round(apply(fit$BIC, 1, max, na.rm = TRUE), 1))
cat("Chosen: G =", fit$G, " covariance model", fit$modelName, " ARI vs truth:",
    round(adjustedRandIndex(fit$classification, truth$true_segment), 3), "\n")
full <- Mclust(Z, G = 1:8, modelNames = "VVV", verbose = FALSE)
cat("Full covariance only:\n")
print(round(full$BIC[, "VVV"], 1))
cat("Chosen: G =", full$G, "\n")

# ---- (text) Numbers in Table 6.2 and 6.3 not printed above ----
m4 <- Mclust(Z, G = 4, verbose = FALSE)
v4 <- Mclust(Z, G = 4, modelNames = "VVV", verbose = FALSE)
cat("(text) Four segments, ARI vs truth: best structure", m4$modelName,
    round(adjustedRandIndex(m4$classification, truth$true_segment), 3),
    " full covariance", round(adjustedRandIndex(v4$classification, truth$true_segment), 3), "\n")
one <- t(sapply(1:20, function(s) { set.seed(s); f <- kmeans(Z, 4)
  c(within = round(f$tot.withinss), ari = round(adjustedRandIndex(f$cluster, truth$true_segment), 3)) }))
best <- min(one[, "within"])
cat("(text) R default single start: best", best, "in", sum(one[, "within"] == best), "of 20; others",
    range(one[one[, "within"] > best, "within"]), "; ARI best", range(one[one[, "within"] == best, "ari"]),
    "; ARI others", range(one[one[, "within"] > best, "ari"]), "\n")
set.seed(42)
kr <- kmeans(customers[, c("annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age")],
             centers = 4, nstart = 25)
cat("(text) R unscaled within SS:", round(kr$tot.withinss), " sizes", sort(kr$size), "\n")
