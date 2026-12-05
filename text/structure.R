# Chapter 18: what one row stands for, before and after tokenizing
# Run from inside the text/ folder.
suppressMessages({library(dplyr); library(tidytext)})

reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)

# one row per review
cat("Rows in reviews.csv:", nrow(reviews), "\n")
print(reviews %>% filter(review_id == "R01200") %>% select(review_id, product, stars, text))

# one row per word occurrence
tokens <- reviews %>% unnest_tokens(word, text)
cat("\nRows after tokenizing:", nrow(tokens), "\n")
print(tokens %>% filter(review_id == "R01200") %>% select(review_id, stars, word) %>% head(6))

# the same average computed at two units
cat("\nAverage stars, one row per review vs one row per word\n")
by_review <- reviews %>% group_by(product) %>% summarise(per_review = round(mean(stars), 2))
by_word   <- tokens  %>% group_by(product) %>% summarise(per_word = round(mean(stars), 2))
print(left_join(by_review, by_word, by = "product"))

# review length by star rating
cat("\nMedian words per review, by stars\n")
print(tokens %>% count(review_id, stars) %>% group_by(stars) %>%
        summarise(median_words = median(n), reviews = n()))

# how vocabulary choices shrink the columns of the document-term matrix
cat("\nDistinct words: all tokens", n_distinct(tokens$word), "\n")
tok_ns <- tokens %>% anti_join(stop_words, by = "word")
cat("Distinct words after removing stop words:", n_distinct(tok_ns$word), "\n")
keep <- tok_ns %>% distinct(review_id, word) %>% count(word) %>% filter(n >= 5)
cat("Distinct words in at least 5 reviews:", nrow(keep), "\n")

# review R01200 as one row of the document-term matrix (nonzero cells only)
cat("\nR01200 as a row of the document-term matrix (nonzero cells)\n")
print(tok_ns %>% filter(review_id == "R01200", word %in% keep$word) %>% count(word))

# reviews that keep almost nothing after stop words are removed
nz <- tok_ns %>% filter(word %in% keep$word) %>% distinct(review_id, word) %>% count(review_id, name = "words_kept")
lost <- reviews %>% left_join(nz, by = "review_id") %>% mutate(words_kept = coalesce(words_kept, 0L))
cat("\nReviews by number of distinct words kept in the matrix\n")
print(table(pmin(lost$words_kept, 6)))
print(head(lost %>% filter(words_kept <= 2) %>% select(review_id, stars, words_kept, text), 4))
