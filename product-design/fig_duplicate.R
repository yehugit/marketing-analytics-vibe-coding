# Figure 10.1: Halverton's predicted total share before and after adding an identical second model.
library(ggplot2)
r <- readRDS("data/simulator_results.rds")
d <- data.frame(
  scenario = factor(rep(c("One model", "Two identical models"), 2), levels = c("One model", "Two identical models")),
  simulator = rep(c("Pooled logit", "Latent class logit"), each = 2),
  share = c(r$s0$pooled[1], r$s1$pooled[1] + r$s1$pooled[4],
            r$s0$latent_class[1], r$s1$latent_class[1] + r$s1$latent_class[4]))
p <- ggplot(d, aes(scenario, share, fill = simulator)) +
  geom_col(position = position_dodge(0.7), width = 0.6) +
  geom_hline(yintercept = r$s0$pooled[1], linetype = "dashed") +
  geom_text(aes(label = sprintf("%.1f%%", share)), position = position_dodge(0.7), vjust = -0.4, size = 3.5) +
  labs(x = NULL, y = "Halverton total share (%)", fill = NULL) +
  scale_fill_grey(start = 0.35, end = 0.7) + theme_minimal(base_size = 12) + theme(legend.position = "bottom")
ggsave("figures/fig10_1_duplicate.png", p, width = 6, height = 4, dpi = 300)
