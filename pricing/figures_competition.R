# Chapter 12: Figure 12.3, reaction functions for the two cone stands.
# Reads data/competition_results.rds. Run from the chapter folder (pricing).
library(ggplot2)
res <- readRDS("data/competition_results.rds")
rf <- res$rf
lines <- rbind(data.frame(x = rf$p_other, y = rf$best, who = "Cobbleford's best response"),
               data.frame(x = rf$best, y = rf$p_other, who = "Rival's best response"))
p <- ggplot(lines, aes(x, y, linetype = who)) +
  geom_line() +
  geom_point(aes(x = 5, y = res$cut), inherit.aes = FALSE, shape = 1, size = 3) +
  geom_point(aes(x = res$eq, y = res$eq), inherit.aes = FALSE, size = 3) +
  annotate("text", x = 5.05, y = res$cut, label = "the cut, rival at $5.00", hjust = 0, size = 3) +
  annotate("text", x = res$eq + 0.05, y = res$eq - 0.08, label = "equilibrium", hjust = 0, size = 3) +
  labs(x = "Rival's price ($)", y = "Cobbleford's price ($)", linetype = NULL) +
  coord_cartesian(xlim = c(3.5, 6), ylim = c(3.5, 6)) +
  theme_minimal() + theme(legend.position = "bottom")
dir.create("figures", showWarnings = FALSE)
ggsave("figures/fig12_3_reaction.png", p, width = 6, height = 5, dpi = 300)
cat("saved\n")
