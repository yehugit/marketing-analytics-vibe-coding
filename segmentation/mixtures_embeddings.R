# Chapter 6 additions: model-based segments (finite mixtures, latent classes)
# and segments from purchase behavior (embeddings). Ferncastle Outfitters, fictional, simulated.
# Run from inside the segmentation folder after ch04_simulate.R and sim_survey_purchases.R.
suppressPackageStartupMessages({library(mclust); library(dplyr)})
options(width = 100)
dir.create("figures", showWarnings = FALSE)

customers <- read.csv("data/ferncastle_customers.csv")
truth     <- read.csv("data/ferncastle_true_segments.csv")
vars <- c("annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age")
X <- customers[, vars]
X$annual_spend <- log(X$annual_spend)
Z <- scale(X)

# ===============================================================
# A. Gaussian mixtures
# ===============================================================
cat("== A1. Mixture models chosen by BIC, G = 1 to 8 ==\n")
set.seed(606)
m_all <- Mclust(Z, G = 1:8, verbose = FALSE)
bic_by_g <- apply(m_all$BIC, 1, max, na.rm = TRUE)
print(round(bic_by_g, 1))
cat("Chosen: G =", m_all$G, " covariance model", m_all$modelName, "\n")
cat("ARI chosen model vs truth:", round(adjustedRandIndex(m_all$classification, truth$true_segment), 3), "\n")
cat("Cross-tab, chosen components by true segment:\n")
print(table(component = m_all$classification, truth = truth$true_segment))

cat("\n== A2. Four components ==\n")
m4 <- Mclust(Z, G = 4, verbose = FALSE)
cat("Covariance model", m4$modelName, " ARI vs truth:",
    round(adjustedRandIndex(m4$classification, truth$true_segment), 3), "\n")
post <- m4$z
maxp <- apply(post, 1, max)
cat("Customers by highest membership probability:\n")
print(table(cut(maxp, c(0, 0.6, 0.8, 0.95, 1), include.lowest = TRUE)))
hard <- as.vector(table(factor(m4$classification, levels = 1:4)))
soft <- round(colSums(post), 1)
cat("Hard counts:", hard, "  Sum of probabilities:", soft, "\n")

cat("\n== A3. Why BIC keeps adding components ==\n")
cat("Distinct values of orders:", length(unique(customers$orders)),
    " share_holiday at its floor or ceiling:", sum(customers$share_holiday %in% c(0.01, 0.99)), "\n")
set.seed(607)
for (nn in c(250, 500, 1000, 2000)) {
  idx <- sample(nrow(Z), nn)
  fit <- Mclust(Z[idx, ], G = 1:8, verbose = FALSE)
  cat("n =", nn, " BIC chooses G =", fit$G, "(", fit$modelName, ")\n")
}
cmb <- clustCombi(m_all)
merged4 <- cmb$classification[[4]]
cat("Eight components merged to four by entropy (clustCombi): ARI vs truth",
    round(adjustedRandIndex(merged4, truth$true_segment), 3), "\n")
png("figures/fig6_5_bic_by_g.png", width = 1400, height = 800, res = 200)
plot(1:8, bic_by_g, type = "b", pch = 19, xlab = "Number of mixture components",
     ylab = "BIC (higher is better in mclust)")
abline(v = 4, lty = 2, col = "gray40")
dev.off()

# ===============================================================
# B. Latent classes from yes/no survey items (EM written out)
# ===============================================================
survey <- read.csv("data/ferncastle_survey.csv")
stru   <- read.csv("data/ferncastle_survey_truth.csv")
Y <- as.matrix(survey[, -1])
lca <- function(Y, K, starts = 20, iters = 500, tol = 1e-8) {
  n <- nrow(Y); J <- ncol(Y); best <- NULL
  for (s in 1:starts) {
    pi_k <- rep(1 / K, K)
    p <- matrix(runif(K * J, 0.2, 0.8), K, J)
    ll_old <- -Inf
    for (it in 1:iters) {
      logf <- sapply(1:K, function(k) Y %*% log(p[k, ]) + (1 - Y) %*% log(1 - p[k, ]) + log(pi_k[k]))
      logf <- matrix(logf, n, K)
      mx <- apply(logf, 1, max)
      ll <- sum(mx + log(rowSums(exp(logf - mx))))
      post <- exp(logf - mx); post <- post / rowSums(post)
      pi_k <- colMeans(post)
      p <- t(post) %*% Y / colSums(post)
      p <- pmin(pmax(p, 1e-4), 1 - 1e-4)
      if (ll - ll_old < tol) break
      ll_old <- ll
    }
    if (is.null(best) || ll > best$ll) best <- list(ll = ll, pi = pi_k, p = p, post = post)
  }
  npar <- (K - 1) + K * J
  best$bic <- -2 * best$ll + npar * log(n)
  best
}
cat("\n== B1. Latent class models, BIC (lower is better here) ==\n")
set.seed(611)
fits <- lapply(1:5, function(K) lca(Y, K))
print(data.frame(classes = 1:5, loglik = round(sapply(fits, `[[`, "ll"), 1),
                 BIC = round(sapply(fits, `[[`, "bic"), 1)))
f3 <- fits[[3]]
ord <- order(-f3$pi)
cat("\nClass sizes (sum of probabilities) and yes-rates by item:\n")
tab <- cbind(share = round(f3$pi[ord], 3), round(f3$p[ord, ], 2))
colnames(tab)[-1] <- colnames(Y)
print(tab)
post3 <- f3$post[, ord]
modal <- apply(post3, 1, which.max)
maxp3 <- apply(post3, 1, max)
cat("\n== B2. Hard versus soft class sizes ==\n")
true_cls <- factor(stru$true_class, levels = c("Performance seekers", "Value hunters", "Casual browsers"))
print(data.frame(class = levels(true_cls),
                 hard_count = as.vector(table(factor(modal, levels = 1:3))),
                 hard_share = round(as.vector(table(factor(modal, levels = 1:3))) / nrow(Y), 3),
                 soft_share = round(colMeans(post3), 3),
                 true_share = round(as.vector(table(true_cls)) / nrow(Y), 3)))
cat("Respondents by highest class probability:\n")
print(table(cut(maxp3, c(0, 0.6, 0.8, 0.95, 1), include.lowest = TRUE)))
correct <- modal == as.integer(true_cls)
cat("Share assigned to their true class: all", round(mean(correct), 3),
    "| max prob < 0.6:", round(mean(correct[maxp3 < 0.6]), 3),
    "| max prob >= 0.8:", round(mean(correct[maxp3 >= 0.8]), 3), "\n")
cat("Smallest class: hard count", sum(modal == 3), " expected count from probabilities",
    round(sum(post3[, 3]), 1), " true count", sum(true_cls == "Casual browsers"), "\n")

# ===============================================================
# C. Segments from purchase behavior: a low-rank embedding
# ===============================================================
products  <- read.csv("data/ferncastle_products.csv")
purchases <- read.csv("data/ferncastle_purchases.csv")
M <- matrix(0, nrow(truth), nrow(products),
            dimnames = list(truth$customer_id, products$product_id))
M[cbind(match(purchases$customer_id, truth$customer_id),
        match(purchases$product_id, products$product_id))] <- purchases$units
cat("\n== C1. The purchase matrix ==\n")
cat("Customers x products:", dim(M), " share of cells with zero:", round(mean(M == 0), 3), "\n")
cat("Units per customer: median", median(rowSums(M)), " max", max(rowSums(M)), "\n")
# First attempt: log counts, centered by product
L <- log1p(M)
sv0 <- svd(scale(L, center = TRUE, scale = FALSE))
cat("Log counts: correlation of dimension 1 scores with total units bought:",
    round(cor(sv0$u[, 1], rowSums(M)), 3), "\n")
set.seed(612)
km0 <- kmeans(sv0$u[, 1:3] %*% diag(sv0$d[1:3]), centers = 4, nstart = 25)
cat("ARI, k-means on log-count embedding vs truth:", round(adjustedRandIndex(km0$cluster, truth$true_segment), 3), "\n")
# Better: residuals from what each customer's volume and each product's popularity predict
P  <- M / sum(M); rmass <- rowSums(P); cmass <- colSums(P)
S  <- (P - outer(rmass, cmass)) / sqrt(outer(rmass, cmass))
sv <- svd(S)
cat("Residual embedding: share of variation in first 6 dimensions:\n")
print(round(sv$d[1:6]^2 / sum(sv$d^2), 3))
cat("Correlation of dimension 1 scores with total units bought:", round(cor(sv$u[, 1], rowSums(M)), 3), "\n")
emb <- sv$u[, 1:3] %*% diag(sv$d[1:3])
set.seed(612)
km_emb <- kmeans(emb, centers = 4, nstart = 25)
cat("ARI, k-means on the 3-dimension residual embedding vs truth:",
    round(adjustedRandIndex(km_emb$cluster, truth$true_segment), 3), "\n")
cat("Products at the two ends of dimension 1:\n")
load1 <- sv$v[, 1]; names(load1) <- products$product_name
o <- order(load1)
print(round(c(load1[head(o, 4)], load1[tail(o, 4)]), 3))

cat("\n== C2. Naming the segments: top sellers versus lift ==\n")
cl <- km_emb$cluster
units_by <- rowsum(M, cl)                      # clusters x products
share_in  <- units_by / rowSums(units_by)
share_all <- colSums(M) / sum(M)
for (k in sort(unique(cl))) {
  top_units <- products$product_name[order(-units_by[k, ])][1:4]
  lift <- share_in[k, ] / share_all
  ok <- units_by[k, ] >= 20
  top_lift <- products$product_name[ok][order(-lift[ok])][1:4]
  cat(sprintf("Cluster %d (n=%d)\n  top units: %s\n  top lift:  %s\n", k, sum(cl == k),
              paste(top_units, collapse = ", "), paste(top_lift, collapse = ", ")))
}
cat("Cross-tab, embedding clusters by true segment:\n")
print(table(cluster = cl, truth = truth$true_segment))
write.csv(data.frame(customer_id = truth$customer_id, emb), "data/r_embedding.csv", row.names = FALSE)
png("figures/fig6_6_embedding.png", width = 1400, height = 1100, res = 200)
plot(emb[, 1], emb[, 2], col = gray(c(0.1, 0.35, 0.6, 0.8))[cl], pch = c(16, 17, 15, 1)[cl], cex = 0.6,
     xlab = "Dimension 1", ylab = "Dimension 2")
dev.off()

# ---- Long purchase rows to a customer-by-product matrix (judgment sweep) ----
local({
  pu <- read.csv("data/ferncastle_purchases.csv"); pr <- read.csv("data/ferncastle_products.csv")
  cat("purchase rows:", nrow(pu), " customers:", length(unique(pu$customer_id)), " products:", length(unique(pu$product_id)), "\n")
  M <- tidyr::pivot_wider(pu, names_from = product_id, values_from = units, values_fill = 0)
  cat("matrix:", nrow(M), "x", ncol(M) - 1, " share of zero cells:", round(mean(as.matrix(M[, -1]) == 0), 3), "\n")
  Mna <- tidyr::pivot_wider(pu, names_from = product_id, values_from = units)
  cat("customers left if missing cells are dropped:", sum(complete.cases(Mna)), "\n")
})
