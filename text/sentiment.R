# Chapter 18: dictionary sentiment, naive and negation-aware
# Run from inside the text/ folder.
suppressMessages({library(dplyr); library(tidytext)})

reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/reviews_truth.csv", stringsAsFactors = FALSE)

# Stars first: the check the dashboard skipped
cat("Average stars by product\n")
print(reviews %>% group_by(product) %>% summarise(n = n(), stars = round(mean(stars), 2)))

bing <- get_sentiments("bing")

# ---- naive: count positive minus negative words, one review at a time ----
tokens <- reviews %>% unnest_tokens(word, text)
naive <- tokens %>%
  inner_join(bing, by = "word") %>%
  count(review_id, sentiment) %>%
  tidyr::pivot_wider(names_from = sentiment, values_from = n, values_fill = 0) %>%
  mutate(score = positive - negative)
scored <- reviews %>% left_join(naive, by = "review_id") %>%
  mutate(score = coalesce(score, 0L))
cat("\nNaive dictionary: share of reviews scored positive, by product\n")
print(scored %>% group_by(product) %>%
        summarise(share_positive = round(mean(score > 0), 3),
                  mean_score = round(mean(score), 3)))

# ---- negation-aware: flip a sentiment word if a negator appears in the
# three words before it (within the same review) ----
negators <- c("not", "no", "never", "nothing", "can't", "cannot", "don't",
              "doesn't", "didn't", "isn't", "wasn't", "won't", "wouldn't", "without")
tok <- tokens %>% group_by(review_id) %>% mutate(pos = row_number()) %>% ungroup()
neg_pos <- tok %>% filter(word %in% negators) %>% select(review_id, npos = pos)
hits <- tok %>% inner_join(bing, by = "word")
flipped <- hits %>% left_join(neg_pos, by = "review_id", relationship = "many-to-many") %>%
  mutate(near = !is.na(npos) & npos < pos & pos - npos <= 3) %>%
  group_by(review_id, pos, word, sentiment) %>%
  summarise(negated = any(near), .groups = "drop") %>%
  mutate(value = ifelse(sentiment == "positive", 1, -1) * ifelse(negated, -1, 1))
aware <- flipped %>% group_by(review_id) %>% summarise(score2 = sum(value))
scored <- scored %>% left_join(aware, by = "review_id") %>%
  mutate(score2 = coalesce(score2, 0))

cat("\nNegation-aware dictionary: share scored positive, by product\n")
print(scored %>% group_by(product) %>%
        summarise(share_positive = round(mean(score2 > 0), 3)))

cat("\nTruth: share of reviews that are positive, by product\n")
print(scored %>% left_join(truth, by = "review_id") %>% group_by(product) %>%
        summarise(share_positive = round(mean(true_sentiment == "Positive"), 3)))

acc <- scored %>% left_join(truth, by = "review_id") %>%
  summarise(naive = mean((score > 0) == (true_sentiment == "Positive")),
            aware = mean((score2 > 0) == (true_sentiment == "Positive")))
cat("\nAccuracy against true sentiment\n"); print(round(acc, 3))
sar <- scored %>% left_join(truth, by = "review_id") %>% filter(sarcastic == 1) %>%
  summarise(n = n(), aware_correct = mean((score2 > 0) == (true_sentiment == "Positive")))
cat("\nSarcastic reviews: count and negation-aware accuracy\n"); print(sar)

# ---- the stop-word trap: remove stop words first, then apply the same rule
cat("\nNegators that tidytext's stop word list removes:\n")
print(intersect(negators, stop_words$word))

saveRDS(scored, "data/sentiment_scores.rds")
