# Chapter 18: the same analyses in R (translation of python/ch18_main.py).
# Run from inside the text/ folder: Rscript translate.R
suppressMessages({library(dplyr); library(tidytext)})

reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/reviews_truth.csv", stringsAsFactors = FALSE)
bing    <- read.csv("data/bing.csv", stringsAsFactors = FALSE)
stop    <- read.csv("data/stop_words.csv", stringsAsFactors = FALSE)
negators <- c("not", "no", "never", "nothing", "can't", "cannot", "don't",
              "doesn't", "didn't", "isn't", "wasn't", "won't", "wouldn't", "without")

# 1. dictionary sentiment: plain count and three-word negation rule
score <- function(tokens) {
  tok <- tokens %>% group_by(review_id) %>% mutate(pos = row_number()) %>% ungroup()
  neg <- tok %>% filter(word %in% negators) %>% select(review_id, npos = pos)
  tok %>% inner_join(bing, by = "word") %>%
    left_join(neg, by = "review_id", relationship = "many-to-many") %>%
    group_by(review_id, pos, sentiment) %>%
    summarise(negated = any(!is.na(npos) & npos < pos & pos - npos <= 3), .groups = "drop") %>%
    mutate(s = ifelse(sentiment == "positive", 1, -1)) %>%
    group_by(review_id) %>% summarise(plain = sum(s), negation = sum(s * ifelse(negated, -1, 1)))
}
shares <- function(sc) reviews %>% left_join(sc, by = "review_id") %>%
  mutate(across(c(plain, negation), ~ coalesce(.x, 0))) %>% group_by(product) %>%
  summarise(plain = round(mean(plain > 0), 3), negation = round(mean(negation > 0), 3)) %>%
  as.data.frame()
tokens <- reviews %>% unnest_tokens(word, text)
cat("Share scored positive, tokens as in the chapter\n"); print(shares(score(tokens)))
cat("Share scored positive, stop words removed right after tokenizing\n")
print(shares(score(tokens %>% anti_join(stop, by = "word"))))

# 2. document-term matrix, tf-idf, and a five-topic factorization
tok <- tokens %>% anti_join(stop, by = "word") %>% filter(!grepl("^[0-9]+$", word))
keep <- tok %>% distinct(review_id, word) %>% count(word) %>% filter(n >= 5)
counts <- tok %>% semi_join(keep, by = "word") %>% count(review_id, word)
docs <- sort(reviews$review_id); vocab <- sort(unique(counts$word))
dtm <- matrix(0, length(docs), length(vocab), dimnames = list(docs, vocab))
dtm[cbind(match(counts$review_id, docs), match(counts$word, vocab))] <- counts$n
tfidf <- sweep(dtm, 2, log(nrow(dtm) / colSums(dtm > 0)), "*")
tfidf <- tfidf / pmax(sqrt(rowSums(tfidf^2)), 1e-12)
nmf <- function(V, k, iters = 400, seed = 1) {     # multiplicative updates, random start
  set.seed(seed)
  W <- matrix(runif(nrow(V) * k), nrow(V), k); H <- matrix(runif(k * ncol(V)), k, ncol(V))
  for (it in seq_len(iters)) {
    H <- H * (t(W) %*% V) / (t(W) %*% W %*% H + 1e-9)
    W <- W * (V %*% t(H)) / (W %*% H %*% t(H) + 1e-9)
  }
  list(W = W, H = H)
}
fit <- nmf(tfidf, 5)
for (j in 1:5) cat(sprintf("Topic %d: %s\n", j, paste(vocab[order(-fit$H[j, ])][1:7], collapse = ", ")))
tab <- table(topic = apply(fit$W, 1, which.max), truth = truth$true_topic[match(docs, truth$review_id)])
print(tab)
cat("Purity:", round(sum(apply(tab, 1, max)) / sum(tab), 3), "\n")

# 3. latent semantic analysis
s <- svd(tfidf, nu = 50, nv = 50)
wv <- s$v[, 1:50] %*% diag(s$d[1:50]); rownames(wv) <- vocab
sims <- wv %*% wv["motor", ] / (sqrt(rowSums(wv^2)) * sqrt(sum(wv["motor", ]^2)))
sims <- sort(sims[rownames(wv) != "motor", 1], decreasing = TRUE)[1:5]
cat("Nearest to motor:", paste(sprintf("%s (%.2f)", names(sims), sims), collapse = ", "), "\n")

# 4. Cohen's kappa on the validation sample
va <- merge(read.csv("data/human_validation.csv"), read.csv("data/assistant_codes.csv"), by = "review_id")
kappa <- function(a, b) {
  lev <- union(a, b); a <- factor(a, lev); b <- factor(b, lev)
  po <- mean(a == b); pe <- sum(prop.table(table(a)) * prop.table(table(b)))
  (po - pe) / (1 - pe)
}
cat(sprintf("Kappa, coder 1 vs coder 2: %.3f; assistant vs reconciled codes: %.3f\n",
            kappa(va$coder1, va$coder2), kappa(va$assistant_theme, va$reference)))
