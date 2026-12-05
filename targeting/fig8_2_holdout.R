# fig8_2_holdout.R -- response to the test catalog by recency score, mailed versus held out
suppressPackageStartupMessages({library(dplyr); library(ggplot2)})
rfm <- readRDS("data/rfm_results.rds")
mailing <- read.csv("data/test_mailing.csv", stringsAsFactors = FALSE)
d <- rfm$v2 %>% inner_join(mailing, by = "customer_id") %>%
  group_by(R, group = ifelse(mailed == 1, "Mailed", "Held out")) %>%
  summarise(rate = mean(ordered), .groups = "drop")
p <- ggplot(d, aes(factor(R), rate, fill = group)) +
  geom_col(position = position_dodge(width = 0.75), width = 0.7) +
  scale_y_continuous(labels = scales::percent) +
  scale_fill_manual(values = c("Held out" = "grey70", "Mailed" = "grey25")) +
  labs(x = "Recency score (5 = most recent)", y = "Ordered within 30 days", fill = NULL) +
  theme_minimal(base_size = 12) + theme(legend.position = "top")
dir.create("figures", showWarnings = FALSE)
ggsave("figures/fig8_2_holdout.png", p, width = 6, height = 4, dpi = 300)
