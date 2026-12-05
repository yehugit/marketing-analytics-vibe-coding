# Store the random subsamples used in "Segments as a Statistical Model" (BIC by sample size)
# as 0/1 columns of data/ferncastle_customers.csv, so that Python and R use the same rows.
# Reproduces the draws in mixtures_embeddings.R (set.seed(607); sample(nrow(Z), nn) for
# nn = 250, 500, 1000, 2000 in that order, with the Mclust fits in between).
# Run from the segmentation folder after ch04_simulate.R. Other columns and rows are unchanged.
suppressPackageStartupMessages(library(mclust))
customers <- read.csv("data/ferncastle_customers.csv")
customers <- customers[, setdiff(names(customers), c("subsample_250", "subsample_500", "subsample_1000"))]
vars <- c("annual_spend", "orders", "share_footwear", "share_camping", "share_holiday", "age")
X <- customers[, vars]
X$annual_spend <- log(X$annual_spend)
Z <- scale(X)
set.seed(607)
for (nn in c(250, 500, 1000, 2000)) {
  idx <- sample(nrow(Z), nn)
  fit <- Mclust(Z[idx, ], G = 1:8, verbose = FALSE)
  cat("n =", nn, " BIC chooses G =", fit$G, "(", fit$modelName, ")\n")
  if (nn < 2000) {
    flag <- integer(nrow(customers)); flag[idx] <- 1L
    customers[[paste0("subsample_", nn)]] <- flag
  }
}
write.csv(customers, "data/ferncastle_customers.csv", row.names = FALSE)
cat("Rows:", nrow(customers), " subsample sizes:",
    colSums(customers[, c("subsample_250", "subsample_500", "subsample_1000")]), "\n")
