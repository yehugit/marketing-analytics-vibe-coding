# ch06_recommend.R -- item-based collaborative filtering on purchase data
suppressPackageStartupMessages(library(dplyr))
orders <- read.csv("data/orders.csv", stringsAsFactors = FALSE)
orders$order_date <- as.Date(orders$order_date)
lines  <- read.csv("data/order_lines.csv")
products <- read.csv("data/products.csv", stringsAsFactors = FALSE)
cutoff <- as.Date("2025-04-01")    # train before, test from cutoff to analysis date

pl <- lines %>% inner_join(orders %>% select(order_id, customer_id, order_date), by = "order_id")
train <- pl %>% filter(order_date <  cutoff) %>% distinct(customer_id, product_id)
test  <- pl %>% filter(order_date >= cutoff) %>% distinct(customer_id, product_id)

cust_ids <- sort(unique(train$customer_id))
B <- matrix(0, length(cust_ids), 30, dimnames = list(cust_ids, 1:30))
B[cbind(match(train$customer_id, cust_ids), train$product_id)] <- 1
cat("Customers with training purchases:", nrow(B), " density:", round(mean(B), 3), "\n")

# item-item cosine similarity
norms <- sqrt(colSums(B))
S <- crossprod(B) / outer(norms, norms)
diag(S) <- 0
cat("Most similar to Fresh pasta:\n")
print(head(sort(S[12, ], decreasing = TRUE), 3))

score_items <- function(B, S) B %*% S       # sum of similarities to items owned

top_k <- function(scores, exclude = NULL, k = 3) {
  if (!is.null(exclude)) scores[exclude == 1] <- -Inf
  t(apply(scores, 1, function(s) order(-s)[1:k]))
}
scores <- score_items(B, S)

# ---- assistant's first evaluation: all purchases, nothing held out ----
allp <- pl %>% distinct(customer_id, product_id)
all_ids <- sort(unique(allp$customer_id))
A <- matrix(0, length(all_ids), 30)
A[cbind(match(allp$customer_id, all_ids), allp$product_id)] <- 1
na <- sqrt(colSums(A))
S_all <- crossprod(A) / outer(na, na)          # diagonal left at 1
rec_naive <- t(apply(A %*% S_all, 1, function(s) order(-s)[1:3]))
hit_naive <- sapply(seq_len(nrow(A)), function(i) any(A[i, rec_naive[i, ]] == 1))
cat("Naive hit rate (same purchases used to build and to check):", round(mean(hit_naive), 3), "\n")

# ---- held-out evaluation: new items bought after the cutoff ----
new_buys <- test %>% filter(customer_id %in% cust_ids) %>%
  anti_join(train, by = c("customer_id", "product_id"))
eval_ids <- intersect(cust_ids, unique(new_buys$customer_id))
idx <- match(eval_ids, cust_ids)
nb <- split(new_buys$product_id, new_buys$customer_id)[eval_ids]
hit_rate <- function(rec) mean(mapply(function(r, b) any(r %in% b),
                                      split(rec, row(rec)), nb))
rec_cf  <- top_k(scores[idx, , drop = FALSE], exclude = B[idx, , drop = FALSE])
pop_counts <- colSums(B)
pop_scores <- matrix(pop_counts, length(idx), 30, byrow = TRUE)
rec_pop <- top_k(pop_scores, exclude = B[idx, , drop = FALSE])
cat("Customers evaluated:", length(idx), "\n")
cat("Held-out hit rate, collaborative filtering:", round(hit_rate(rec_cf), 3), "\n")
cat("Held-out hit rate, best sellers:", round(hit_rate(rec_pop), 3), "\n")

set.seed(2)
rand_scores <- matrix(runif(length(idx) * 30), length(idx), 30)
cat("Held-out hit rate, random:", round(hit_rate(top_k(rand_scores, exclude = B[idx, , drop = FALSE])), 3), "\n")
saveRDS(list(S = S, B = B), "data/recommend_results.rds")
