# Chapter 18: bag of words, tf-idf, and topics by nonnegative matrix factorization
# Run from inside the text/ folder.
suppressMessages({library(dplyr); library(tidytext)})

reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/reviews_truth.csv", stringsAsFactors = FALSE)
reviews$date <- as.Date(reviews$date)

# ---- document-term matrix ----
# For topics, drop stop words and words that appear in fewer than 5 reviews.
tok <- reviews %>% unnest_tokens(word, text) %>%
  anti_join(stop_words, by = "word") %>%
  filter(!grepl("^[0-9]+$", word))
keep <- tok %>% distinct(review_id, word) %>% count(word) %>% filter(n >= 5)
tok <- tok %>% semi_join(keep, by = "word")
counts <- tok %>% count(review_id, word)

docs  <- sort(unique(reviews$review_id))
vocab <- sort(unique(counts$word))
dtm <- matrix(0, length(docs), length(vocab), dimnames = list(docs, vocab))
dtm[cbind(match(counts$review_id, docs), match(counts$word, vocab))] <- counts$n
cat("Document-term matrix:", nrow(dtm), "reviews x", ncol(dtm), "words;",
    round(100 * mean(dtm > 0), 1), "percent of cells nonzero\n")

# tf-idf: weight each count by how rare the word is across reviews
idf   <- log(nrow(dtm) / colSums(dtm > 0))
tfidf <- sweep(dtm, 2, idf, "*")
tfidf <- tfidf / pmax(sqrt(rowSums(tfidf^2)), 1e-12)   # each review to length 1

# ---- nonnegative matrix factorization (multiplicative updates) ----
# V (reviews x words) is approximated by W (reviews x k) %*% H (k x words)
nmf <- function(V, k, iters = 400, seed = 1) {
  set.seed(seed)
  W <- matrix(runif(nrow(V) * k), nrow(V), k)
  H <- matrix(runif(k * ncol(V)), k, ncol(V))
  for (it in seq_len(iters)) {
    H <- H * (t(W) %*% V) / (t(W) %*% W %*% H + 1e-9)
    W <- W * (V %*% t(H)) / (W %*% H %*% t(H) + 1e-9)
  }
  list(W = W, H = H, err = sqrt(sum((V - W %*% H)^2)))
}

top_words <- function(H, n = 7) apply(H, 1, function(h) paste(colnames(H)[order(-h)][1:n], collapse = ", "))

fit5 <- nmf(tfidf, 5)
colnames(fit5$H) <- vocab
cat("\nFive topics, top words\n")
tw <- top_words(fit5$H)
for (j in seq_along(tw)) cat(sprintf("Topic %d: %s\n", j, tw[j]))

assign5 <- apply(fit5$W, 1, which.max)
tab <- table(topic = assign5, truth = truth$true_topic[match(docs, truth$review_id)])
cat("\nReviews in each estimated topic, by true topic\n"); print(tab)
cat("Purity, five topics:", round(sum(apply(tab, 1, max)) / sum(tab), 3), "\n")

# ---- the analyst's chart: share of Gale reviews in each topic, before and after March 2026
d <- data.frame(review_id = docs, topic = assign5) %>%
  left_join(reviews, by = "review_id") %>% left_join(truth, by = "review_id") %>%
  filter(product == "Gale") %>%
  mutate(period = ifelse(date >= as.Date("2026-03-01"), "after", "before"))
cat("\nGale: share of reviews by estimated topic, before and after March 2026\n")
print(round(prop.table(table(d$period, d$topic), 1), 3))
cat("\nGale: share of reviews by TRUE topic, before and after March 2026\n")
print(round(prop.table(table(d$period, d$true_topic), 1), 3))

# ---- six topics and other random starts ----
for (s in 1:3) {
  f <- nmf(tfidf, 6, seed = s); colnames(f$H) <- vocab
  a <- apply(f$W, 1, which.max)
  tt <- table(a, truth$true_topic[match(docs, truth$review_id)])
  purity <- sum(apply(tt, 1, max)) / sum(tt)
  cat(sprintf("\nk = 6, seed %d: purity %.3f, error %.2f\n", s, purity, f$err))
  for (j in 1:6) cat(sprintf("  Topic %d: %s\n", j, top_words(f$H)[j]))
}

saveRDS(list(docs = docs, vocab = vocab, dtm = dtm, tfidf = tfidf, assign5 = assign5, fit5 = fit5),
        "data/topics.rds")
