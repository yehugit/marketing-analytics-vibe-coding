# Chapter 18: from codes to decisions. Themes, ratings, and a dated event.
suppressMessages(library(dplyr))
reviews <- read.csv("data/reviews.csv", stringsAsFactors = FALSE)
truth   <- read.csv("data/reviews_truth.csv", stringsAsFactors = FALSE)
codes   <- read.csv("data/assistant_codes.csv", stringsAsFactors = FALSE)
d <- reviews %>% left_join(codes, by = "review_id") %>% left_join(truth, by = "review_id") %>%
  mutate(date = as.Date(date),
         period = ifelse(date >= as.Date("2026-03-01"), "Mar 2026 on", "before Mar 2026"))

cat("Gale reviews: count, average stars, and share 1-2 stars by assistant theme\n")
print(d %>% filter(product == "Gale") %>% group_by(assistant_theme) %>%
        summarise(n = n(), low = round(mean(stars <= 2), 2), stars = round(mean(stars), 2)) %>%
        arrange(stars))

cat("\nGale: durability share of reviews before and after the supplier change\n")
print(d %>% filter(product == "Gale") %>% group_by(period) %>%
        summarise(n = n(),
                  assistant = round(mean(assistant_theme == "durability"), 3),
                  truth = round(mean(true_topic == "durability"), 3)))

cat("\nEmber (no supplier change): durability share before and after\n")
print(d %>% filter(product == "Ember") %>% group_by(period) %>%
        summarise(n = n(), assistant = round(mean(assistant_theme == "durability"), 3),
                  truth = round(mean(true_topic == "durability"), 3)))

# monthly durability share for the figure
m <- d %>% mutate(month = format(date, "%Y-%m")) %>% group_by(product, month) %>%
  summarise(share = mean(assistant_theme == "durability"), n = n(), .groups = "drop")
write.csv(m, "data/durability_monthly.csv", row.names = FALSE)

suppressMessages(library(ggplot2))
m$month_date <- as.Date(paste0(m$month, "-01"))
p <- ggplot(m, aes(month_date, share, linetype = product)) + geom_line() +
  geom_vline(xintercept = as.Date("2026-03-01"), linetype = "dotted") +
  labs(x = NULL, y = "Share of reviews coded durability", linetype = NULL) +
  theme_minimal(base_size = 11)
ggsave("figures/fig18_2_durability_trend.png", p, width = 6.5, height = 3.5, dpi = 300)
