# Chapter 4: cluster analysis of Ferncastle Outfitters customers (fictional, simulated).
suppressPackageStartupMessages({library(dplyr); library(cluster); library(mclust); library(ggplot2)})
options(width = 100)

customers <- read.csv("data/ferncastle_customers.csv")
truth     <- read.csv("data/ferncastle_true_segments.csv")
vars <- c("annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age")
X <- customers[, vars]

cat("== Standard deviations of the clustering variables ==\n")
print(round(sapply(X, sd), 3))

# ---- The planted error: k-means on unscaled variables ----
set.seed(42)
km_raw <- kmeans(X, centers = 4, nstart = 25)
cat("\n== Unscaled k-means: cluster sizes and means ==\n")
prof_raw <- aggregate(X, by = list(cluster = km_raw$cluster), FUN = mean)
prof_raw$size <- as.vector(table(km_raw$cluster))
print(round(prof_raw[order(prof_raw$annual_spend), ], 2))
cat("Adjusted Rand index vs true segments (unscaled):",
    round(adjustedRandIndex(km_raw$cluster, truth$true_segment), 3), "\n")
cat("Cross-tab unscaled clusters by true segment:\n")
print(table(cluster = km_raw$cluster, truth = truth$true_segment))
cat("Share of between-cluster sum of squares from annual_spend:\n")
centers_raw <- km_raw$centers
bss_by_var <- sapply(vars, function(v) sum(km_raw$size * (centers_raw[, v] - mean(X[[v]]))^2))
print(round(bss_by_var / sum(bss_by_var), 4))

# ---- The fix: scale first ----
Z <- scale(X)
set.seed(42)
km <- kmeans(Z, centers = 4, nstart = 25)
cat("\n== Scaled k-means: profile in original units ==\n")
prof <- aggregate(X, by = list(cluster = km$cluster), FUN = mean)
prof$size <- as.vector(table(km$cluster))
print(round(prof, 2))
cat("Adjusted Rand index vs true segments (scaled):",
    round(adjustedRandIndex(km$cluster, truth$true_segment), 3), "\n")
cat("Cross-tab scaled clusters by true segment:\n")
print(table(cluster = km$cluster, truth = truth$true_segment))

# ---- Refinement: spending is skewed, so cluster on its logarithm ----
cat("\n== Spending is skewed ==\n")
cat("median", round(median(X$annual_spend)), " mean", round(mean(X$annual_spend)),
    " max", round(max(X$annual_spend)), "\n")
X_log <- X; X_log$annual_spend <- log(X_log$annual_spend)
Z_scaled_raw <- Z
Z <- scale(X_log)
set.seed(42)
km <- kmeans(Z, centers = 4, nstart = 25)
prof <- aggregate(X, by = list(cluster = km$cluster), FUN = mean)
prof$size <- as.vector(table(km$cluster))
cat("Log-spend k-means: profile in original units\n")
print(round(prof, 2))
cat("Adjusted Rand index vs true segments (log spend, scaled):",
    round(adjustedRandIndex(km$cluster, truth$true_segment), 3), "\n")
print(table(cluster = km$cluster, truth = truth$true_segment))

# ---- Choosing k ----
cat("\n== Choosing k: total within SS and average silhouette ==\n")
d <- dist(Z)
choose <- t(sapply(2:8, function(k) {
  set.seed(42)
  fit <- kmeans(Z, centers = k, nstart = 25)
  sil <- mean(silhouette(fit$cluster, d)[, "sil_width"])
  c(k = k, within_ss = round(fit$tot.withinss), avg_silhouette = round(sil, 3))
}))
print(choose)
png("figures/fig4_elbow_silhouette.png", width = 1600, height = 700, res = 200)
par(mfrow = c(1, 2))
plot(choose[, "k"], choose[, "within_ss"], type = "b", pch = 19,
     xlab = "Number of clusters", ylab = "Total within-cluster sum of squares")
plot(choose[, "k"], choose[, "avg_silhouette"], type = "b", pch = 19,
     xlab = "Number of clusters", ylab = "Average silhouette width")
dev.off()

# ---- One random start versus many ----
cat("\n== One start versus 25 starts (scaled data, k = 4) ==\n")
one_start <- sapply(1:20, function(s) {
  set.seed(s)
  fit <- kmeans(Z, centers = 4, nstart = 1)
  c(seed = s, within = round(fit$tot.withinss), ari = round(adjustedRandIndex(fit$cluster, truth$true_segment), 3))
})
print(t(one_start))
cat("Best within SS with nstart = 25:", round(km$tot.withinss), "\n")

# ---- Hierarchical clustering ----
cat("\n== Hierarchical clustering, Ward linkage ==\n")
hc <- hclust(d, method = "ward.D2")
hc4 <- cutree(hc, k = 4)
cat("Sizes:", as.vector(table(hc4)), "\n")
cat("ARI hierarchical vs truth:", round(adjustedRandIndex(hc4, truth$true_segment), 3), "\n")
cat("ARI hierarchical vs k-means:", round(adjustedRandIndex(hc4, km$cluster), 3), "\n")
hc_single <- cutree(hclust(d, method = "single"), k = 4)
cat("Single linkage sizes:", as.vector(table(hc_single)),
    " ARI vs truth:", round(adjustedRandIndex(hc_single, truth$true_segment), 3), "\n")
png("figures/fig4_dendrogram.png", width = 1600, height = 900, res = 200)
plot(hc, labels = FALSE, hang = -1, main = "", xlab = "Customers", sub = "",
     ylab = "Merge height (Ward linkage)")
rect.hclust(hc, k = 4, border = "gray30")
dev.off()

# ---- Segment profiles with the other fields ----
cat("\n== Scaled k-means clusters: children and tent purchase ==\n")
customers$cluster <- km$cluster
print(customers %>% group_by(cluster) %>%
        summarise(size = n(), pct_kids = round(100 * mean(has_kids == "Yes")),
                  pct_tent = round(100 * mean(bought_family_tent == "Yes")),
                  median_spend = round(median(annual_spend)), .groups = "drop"))

# ---- Limits: data with no segments ----
cat("\n== Data with no segments ==\n")
noseg <- read.csv("data/ferncastle_noseg.csv")
Zn <- scale(noseg)
set.seed(42)
km_n <- kmeans(Zn, centers = 4, nstart = 25, iter.max = 50)
cat("Sizes:", as.vector(table(km_n$cluster)), "\n")
dn <- dist(Zn)
cat("Average silhouette, no-segment data, k = 4:",
    round(mean(silhouette(km_n$cluster, dn)[, "sil_width"]), 3), "\n")
cat("Average silhouette by k (no-segment data):\n")
print(sapply(2:6, function(k) { set.seed(42); f <- kmeans(Zn, k, nstart = 25, iter.max = 50)
  round(mean(silhouette(f$cluster, dn)[, "sil_width"]), 3) }))
prof_n <- aggregate(noseg, by = list(cluster = km_n$cluster), FUN = mean)
print(round(prof_n, 2))

# save labels for the Python comparison
write.csv(data.frame(customer_id = customers$customer_id, r_cluster = km$cluster),
          "data/r_kmeans_labels.csv", row.names = FALSE)

# ---- Three clusters on the log-spend data, for the choice of k ----
cat("\n== k = 3 on log spend, scaled ==\n")
set.seed(42)
km3 <- kmeans(Z, centers = 3, nstart = 25)
p3 <- aggregate(X, by = list(cluster = km3$cluster), FUN = mean)
p3$size <- as.vector(table(km3$cluster))
print(round(p3, 2))
print(table(cluster = km3$cluster, truth = truth$true_segment))

cat("\n== Share of customers and of annual spending by segment (log-spend k-means) ==\n")
print(customers %>% group_by(cluster) %>%
        summarise(customers = n(), spend = sum(annual_spend)) %>%
        mutate(pct_customers = round(100 * customers / sum(customers), 1),
               pct_spend = round(100 * spend / sum(spend), 1)))

# ---- What the distance sees: two pairs of customers, raw vs scaled ----
# (judgment sweep addition; run after the objects above exist)
local({
  cu  <- read.csv("data/ferncastle_customers.csv")
  vv  <- c("annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age")
  sdv <- sapply(cu[, vv], sd)
  sqd <- function(id1, id2, s = NULL) {
    d <- unlist(cu[cu$customer_id == id1, vv]) - unlist(cu[cu$customer_id == id2, vv])
    if (!is.null(s)) d <- d / s
    round(c(d^2, total = sum(d^2)), 3)
  }
  print(cu[cu$customer_id %in% c("C1591", "C0318", "C0053", "C0949"), c("customer_id", vv)])
  cat("Raw, runner C1591 vs gift buyer C0318:\n");      print(sqd("C1591", "C0318"))
  cat("Raw, gift buyers C0053 vs C0949:\n");            print(sqd("C0053", "C0949"))
  cat("Scaled, runner C1591 vs gift buyer C0318:\n");   print(sqd("C1591", "C0318", sdv))
  cat("Scaled, gift buyers C0053 vs C0949:\n");         print(sqd("C0053", "C0949", sdv))
  # binary fields added to the base (left out in the chapter)
  tr <- read.csv("data/ferncastle_true_segments.csv")
  cu <- merge(cu, tr, by = "customer_id", sort = FALSE)
  Xl <- cu[, vv]; Xl$annual_spend <- log(Xl$annual_spend)
  Xb <- Xl; Xb$has_kids <- as.numeric(cu$has_kids == "Yes"); Xb$income_high <- as.numeric(cu$income_band == "High")
  set.seed(606); k1 <- kmeans(scale(Xl), 4, nstart = 25)
  set.seed(606); k2 <- kmeans(scale(Xb), 4, nstart = 25)
  cat("ARI six fields:", round(mclust::adjustedRandIndex(k1$cluster, cu$true_segment), 3),
      " with has_kids and income added:", round(mclust::adjustedRandIndex(k2$cluster, cu$true_segment), 3), "\n")
})
