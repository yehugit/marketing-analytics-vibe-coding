# Chapter 20 figures. Run from this folder after analysis_survey.R and analysis_agents.R.
suppressMessages({library(ggplot2); library(tidyr)})
curve <- readRDS("data/demand_curves.rds")
d <- pivot_longer(curve, -price, names_to = "source", values_to = "share")
d$source <- factor(d$source, levels = c("synthetic", "human", "truth"),
                   labels = c("Synthetic survey (2,000 personas)", "Human survey (1,200)", "Truth (population)"))
p1 <- ggplot(d, aes(price, share, linetype = source)) + geom_line(linewidth = 0.8) +
  geom_vline(xintercept = 3.99, color = "grey50") +
  scale_y_continuous(labels = scales::percent) +
  labs(x = "Price ($)", y = "Share who would buy", linetype = NULL) +
  theme_minimal(base_size = 12) + theme(legend.position = "bottom", legend.direction = "vertical")
ggsave("figures/fig20_1_demand_curves.png", p1, width = 6, height = 4.5, dpi = 300)

r <- readRDS("data/agent_results.rds")
p2 <- ggplot(r, aes(agent_share, -elasticity_at_100)) + geom_line() + geom_point(size = 2) +
  scale_x_continuous(labels = scales::percent) +
  labs(x = "Share of shoppers using an AI agent", y = "Price elasticity of retailer A's demand (absolute value)") +
  theme_minimal(base_size = 12)
ggsave("figures/fig20_2_agent_elasticity.png", p2, width = 6, height = 4, dpi = 300)
