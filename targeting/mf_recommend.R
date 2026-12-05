# mf_recommend.R -- recommendations from a low-rank factorization of the purchase
# matrix, compared with the item-based method on held-out purchases.
# Run from this folder after ch06_simulate.R. Plain ASCII.
suppressPackageStartupMessages(library(dplyr))
orders <- read.csv("data/orders.csv", stringsAsFactors = FALSE)
orders$order_date <- as.Date(orders$order_date)
lines  <- read.csv("data/order_lines.csv")
products <- read.csv("data/products.csv", stringsAsFactors = FALSE)
cutoff <- as.Date("2025-04-01")

pl <- lines %>% inner_join(orders %>% select(order_id, customer_id, order_date), by = "order_id")
train <- pl %>% filter(order_date <  cutoff) %>% distinct(customer_id, product_id)
test  <- pl %>% filter(order_date >= cutoff) %>% distinct(customer_id, product_id)
cust_ids <- sort(unique(train$customer_id))
B <- matrix(0, length(cust_ids), 30, dimnames = list(cust_ids, 1:30))
B[cbind(match(train$customer_id, cust_ids), train$product_id)] <- 1

new_buys <- test %>% filter(customer_id %in% cust_ids) %>%
  anti_join(train, by = c("customer_id", "product_id"))
eval_ids <- intersect(cust_ids, unique(new_buys$customer_id))
idx <- match(eval_ids, cust_ids)
nb <- split(new_buys$product_id, new_buys$customer_id)[eval_ids]
top_k <- function(scores, exclude, k = 3) {
  scores[exclude == 1] <- -Inf
  t(apply(scores, 1, function(s) order(-s)[1:k]))
}
hit_rate <- function(scores) {
  rec <- top_k(scores[idx, , drop = FALSE], B[idx, , drop = FALSE])
  mean(mapply(function(r, b) any(r %in% b), split(rec, row(rec)), nb))
}

# ---- low-rank factorization by truncated singular value decomposition ----
# Centering each product column removes raw popularity from the factors;
# it is added back so popular products are not ignored.
mu <- colMeans(B)
Bc <- sweep(B, 2, mu)
sv <- svd(Bc)
recon <- function(k) {
  if (k == 0) return(matrix(mu, nrow(B), 30, byrow = TRUE))
  sweep(sv$u[, 1:k, drop = FALSE] %*% diag(sv$d[1:k], k) %*% t(sv$v[, 1:k, drop = FALSE]), 2, mu, "+")
}
cat("Share of variation in the centered matrix captured by each factor:\n")
print(round(sv$d^2 / sum(sv$d^2), 3)[1:10])

# training fit versus held-out accuracy by rank
ks <- c(0, 1, 2, 3, 4, 6, 8, 12, 20, 29)
res <- t(sapply(ks, function(k) {
  R <- recon(k)
  c(rank = k, train_error = round(mean((B - R)^2), 4), heldout_hit = round(hit_rate(R), 3))
}))
print(res)

# choosing the rank honestly: split the TRAINING period again (validation set)
cut2 <- as.Date("2024-10-01")
tr2 <- pl %>% filter(order_date < cut2) %>% distinct(customer_id, product_id)
va2 <- pl %>% filter(order_date >= cut2, order_date < cutoff) %>% distinct(customer_id, product_id)
ids2 <- sort(unique(tr2$customer_id))
B2 <- matrix(0, length(ids2), 30); B2[cbind(match(tr2$customer_id, ids2), tr2$product_id)] <- 1
nb2 <- va2 %>% filter(customer_id %in% ids2) %>% anti_join(tr2, by = c("customer_id", "product_id"))
e2 <- intersect(ids2, unique(nb2$customer_id)); i2 <- match(e2, ids2)
nbl2 <- split(nb2$product_id, nb2$customer_id)[e2]
mu2 <- colMeans(B2); sv2 <- svd(sweep(B2, 2, mu2))
val_hit <- sapply(ks, function(k) {
  R <- if (k == 0) matrix(mu2, nrow(B2), 30, byrow = TRUE) else
    sweep(sv2$u[, 1:k, drop = FALSE] %*% diag(sv2$d[1:k], k) %*% t(sv2$v[, 1:k, drop = FALSE]), 2, mu2, "+")
  R[B2 == 1] <- -Inf
  rec <- t(apply(R[i2, , drop = FALSE], 1, function(s) order(-s)[1:3]))
  mean(mapply(function(r, b) any(r %in% b), split(rec, row(rec)), nbl2))
})
cat("Validation hit rate by rank (chosen within the training period):\n")
print(setNames(round(val_hit, 3), ks))
k_best <- ks[which.max(val_hit)]
cat("Rank chosen on validation data:", k_best, "\n")

# item-based method for comparison (as in ch06_recommend.R)
norms <- sqrt(colSums(B)); S <- crossprod(B) / outer(norms, norms); diag(S) <- 0
cat("Held-out hit rate, item-based:", round(hit_rate(B %*% S), 3),
    " factorization at chosen rank:", round(hit_rate(recon(k_best)), 3), "\n")

# what the factors mean: largest loadings on the first two factors
for (f in 1:2) {
  o <- order(sv$v[, f])
  cat("Factor", f, "low end:", paste(products$product[head(o, 3)], collapse = ", "),
      "| high end:", paste(products$product[tail(o, 3)], collapse = ", "), "\n")
}
saveRDS(list(res = res, val_hit = val_hit, k_best = k_best), "data/mf_results.rds")
