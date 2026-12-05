# Chapter 18: words as positions, latent semantic analysis by singular value
# decomposition of the tf-idf matrix. Run after topics.R.
tp <- readRDS("data/topics.rds")
X <- tp$tfidf

s <- svd(X, nu = 50, nv = 50)
k <- 50
cat("Share of tf-idf variation kept by the first", k, "dimensions:",
    round(sum(s$d[1:k]^2) / sum(s$d^2), 3), "\n")

# word vectors: rows of V scaled by the singular values
wv <- s$v[, 1:k] %*% diag(s$d[1:k])
rownames(wv) <- colnames(X)
cosine <- function(a, b) sum(a * b) / sqrt(sum(a^2) * sum(b^2))
nearest <- function(w, n = 6) {
  sims <- apply(wv, 1, cosine, b = wv[w, ])
  sims <- sort(sims[names(sims) != w], decreasing = TRUE)[1:n]
  paste(sprintf("%s (%.2f)", names(sims), sims), collapse = ", ")
}
for (w in c("motor", "cracked", "loud", "died", "price")) cat(sprintf("Nearest to %-8s %s\n", w, nearest(w)))

# document vectors and a search by meaning: reviews closest to a query that
# shares no exact words with many of them
dv <- s$u[, 1:k] %*% diag(s$d[1:k])
query <- c("motor", "died", "smoke")
qv <- colSums(wv[intersect(query, rownames(wv)), , drop = FALSE])
sims <- apply(dv, 1, cosine, b = qv)
reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/reviews_truth.csv", stringsAsFactors = FALSE)
top <- order(-sims)[1:200]
ids <- tp$docs[top]
cat("\nTop 200 reviews for the query 'motor died smoke':\n")
print(table(truth$true_topic[match(ids, truth$review_id)]))
has_word <- grepl("died|smoke", reviews$text[match(ids, reviews$review_id)])
cat("Of these, reviews that contain neither 'died' nor 'smoke':", sum(!has_word), "\n")
