# Chapter 18, Figure 18.1: share of reviews scored positive, three ways
suppressMessages({library(dplyr); library(ggplot2)})
s <- readRDS("data/sentiment_scores.rds")
truth <- read.csv("data/reviews_truth.csv")
x <- s %>% left_join(truth, by = "review_id") %>% group_by(product) %>%
  summarise(`Word count, no negation` = mean(score > 0),
            `Negation-aware` = mean(score2 > 0),
            `True sentiment` = mean(true_sentiment == "Positive")) %>%
  tidyr::pivot_longer(-product, names_to = "method", values_to = "share")
x$method <- factor(x$method, c("Word count, no negation", "Negation-aware", "True sentiment"))
p <- ggplot(x, aes(method, share, fill = product)) + geom_col(position = "dodge") +
  scale_fill_grey(start = 0.35, end = 0.75) +
  labs(x = NULL, y = "Share of reviews positive", fill = NULL) + theme_minimal(base_size = 11)
ggsave("figures/fig18_1_sentiment.png", p, width = 6.5, height = 3.5, dpi = 300)
