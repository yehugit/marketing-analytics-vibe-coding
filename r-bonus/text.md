# Chapter 18. Text Analytics: What Are Customers Saying?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

R can run every step of this chapter. Its tidytext package splits text into one row per word and supplies the Bing lexicon and the stop word list saved in stop_words.csv, and base R computes the singular value decomposition. Base R has no nonnegative matrix factorization, and the add-on package for it could not be installed in the workspace used to write this book, so the translation writes the short update loop of Lee and Seung (1999) itself.

> **Prompt**
>
> Translate the chapter's Python analysis into R: dictionary sentiment with the lexicon in data/bing.csv and the three-word negation rule, the document-term matrix and tf-idf weighting with the stop words in data/stop_words.csv, a five-topic nonnegative matrix factorization, a 50-dimension latent semantic analysis, and Cohen's kappa on the validation sample. Score sentiment a second time with stop words removed right after tokenizing, to see whether the order of the steps matters.

The sentiment part of the translation scores the reviews both ways:

```r
suppressMessages({library(dplyr); library(tidytext)})
reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
bing    <- read.csv("data/bing.csv", stringsAsFactors = FALSE)
stop    <- read.csv("data/stop_words.csv", stringsAsFactors = FALSE)
negators <- c("not", "no", "never", "nothing", "can't", "cannot", "don't",
              "doesn't", "didn't", "isn't", "wasn't", "won't", "wouldn't", "without")
score <- function(tokens) {         # plain score and three-word negation rule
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
```

```text
Share scored positive, tokens as in the chapter
  product plain negation
1   Ember 0.382    0.768
2    Gale 0.534    0.553
Share scored positive, stop words removed right after tokenizing
  product plain negation
1   Ember 0.387    0.387
2    Gale 0.488    0.488
```

**Table 18.5.** The chapter's results in Python and R, with true values

| Quantity | Python | R | Truth |
|---|---|---|---|
| Ember share positive, plain word count | 0.382 | 0.382 | 0.778 |
| Gale share positive, plain word count | 0.534 | 0.534 | 0.557 |
| Ember and Gale share positive, negation rule | 0.768, 0.553 | 0.768, 0.553 | 0.778, 0.557 |
| Ember and Gale share positive, negation rule, stop words removed first | 0.387, 0.488 | 0.387, 0.488 | 0.778, 0.557 |
| Document-term matrix, reviews x words | 2,791 x 141 | 2,791 x 141 |  |
| Purity of the five-topic factorization | 0.834 | 0.849 |  |
| Noise and durability merged into one topic | yes (686 reviews) | yes (686 reviews) | separate in truth |
| Nearest word to "motor" in latent semantic analysis | quiet (0.77) | quiet (0.77) |  |
| Kappa, coder 1 versus coder 2 | 0.883 | 0.883 |  |
| Kappa, assistant versus reconciled human codes | 0.919 | 0.919 |  |

Most rows agree exactly. Both languages read the same files, split the reviews into the same 49,023 words, apply the same stop word list and weighting formula, and compute the same exact singular value decomposition, so the sentiment shares, the 2,791 by 141 matrix, the nearest words, and both kappas match to every decimal shown. The agreement is earned: the prompts in the main text named the choices, such as keeping apostrophes inside words and using stop_words.csv, that a translation would otherwise leave to its defaults.

The second sentiment result shows how easily that agreement breaks. With stop words removed before scoring, the negation rule changes nothing: the shares with and without it are identical, 0.387 for the Ember and 0.488 for the Gale, and the Gale again comes out ahead. Every negator is on the stop word list, so the rule never sees one. The list also contains five words the lexicon scores, "good," "great," "well," "work," and "problems," which is why even the plain count moves. The code runs without a warning, and the output looks like a sentiment analysis. Python gives the same numbers when the steps run in the same order, and scikit-learn's default tokenizer and English stop list do the same damage, as Exercise 4 asks you to show.

The topic models differ because the algorithms differ. Python's factorization uses scikit-learn's solver and its random number generator; the R translation uses the multiplicative updates of Lee and Seung (1999) and R's generator. The two start from different random values and stop at different solutions. Both put the 346 durability reviews and the 340 noise reviews into one topic with the same seven top words, so the planted error of the section on topics survives translation. They differ in where some cleaning reviews go: R puts 68 with delivery and 12 with price, Python 103 with delivery and 18 with price, which gives R the higher purity, 0.849 against 0.834. Neither is the right answer. Other seeds give other splits in either language, and with some seeds the Python factorization merges durability with delivery instead of noise.

The lesson is the one this book keeps returning to. A translation that runs is not a translation that agrees. Text processing is full of defaults and habits, such as lowercasing, token patterns, stop lists, the order of steps, weighting formulas, and random starts, and each can change the answer without changing anything else about the output.
