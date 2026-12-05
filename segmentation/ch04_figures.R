# Chapter 4 figures (black-and-white friendly). Ferncastle Outfitters, simulated data.
suppressPackageStartupMessages({library(dplyr); library(ggplot2)})
monthly <- read.csv("data/ferncastle_monthly.csv")
trips   <- read.csv("data/ferncastle_trips.csv")
customers <- read.csv("data/ferncastle_customers.csv")
labels <- read.csv("data/r_kmeans_labels.csv")

# Figure 4.1: monthly units by product group, one line style per group
monthly$date <- as.Date(sprintf("%d-%02d-01", monthly$year, monthly$month))
p1 <- ggplot(monthly, aes(date, units, linetype = group, shape = group)) +
  geom_line() + geom_point(size = 1.4) +
  labs(x = NULL, y = "Units sold per month", linetype = NULL, shape = NULL) +
  theme_bw() + theme(legend.position = "top")
ggsave("figures/fig4_1_monthly_units.png", p1, width = 7, height = 3.6, dpi = 300)

# Figure 4.2: trip spending by age, overall and by party
trips$age_group <- cut(trips$age, c(24, 34, 44, 54, 65), labels = c("25-34", "35-44", "45-54", "55-65"))
by_party <- trips %>% group_by(age_group, party) %>% summarise(avg = mean(trip_spend), .groups = "drop")
overall  <- trips %>% group_by(age_group) %>% summarise(avg = mean(trip_spend)) %>% mutate(party = "All bookings")
both <- bind_rows(by_party, overall)
p2 <- ggplot(both, aes(age_group, avg, group = party, linetype = party, shape = party)) +
  geom_line() + geom_point(size = 2) +
  scale_y_continuous(limits = c(0, NA)) +
  labs(x = "Age group", y = "Average spending per trip ($)", linetype = NULL, shape = NULL) +
  theme_bw() + theme(legend.position = "top")
ggsave("figures/fig4_2_trip_spend.png", p2, width = 6, height = 3.6, dpi = 300)

# Figure 4.5: bubble chart of the four segments (orders, spend per order, size)
customers$cluster <- labels$r_cluster
seg <- customers %>% group_by(cluster) %>%
  summarise(spend_per_order = sum(annual_spend) / sum(orders), orders = mean(orders), size = n())
p3 <- ggplot(seg, aes(orders, spend_per_order, size = size)) +
  geom_point(shape = 21, fill = "gray70", color = "black") +
  geom_text(aes(label = paste("Cluster", cluster)), size = 3, vjust = -2.2) +
  scale_size_area(max_size = 18) +
  scale_x_continuous(limits = c(0, 11)) + scale_y_continuous(limits = c(0, 300)) +
  labs(x = "Average orders per year", y = "Spending per order ($)", size = "Customers") +
  theme_bw()
ggsave("figures/fig4_5_segment_bubbles.png", p3, width = 6, height = 4, dpi = 300)
print(seg)
