# Chapter 16 review check: what the 64 percent figure covers, how many
# cells a true 1.5-point lift should push past p < 0.05, and on which
# scale the simulation holds the coupon effect constant across cells.
# Run from the experiments folder. Plain ASCII output.
suppressPackageStartupMessages(library(dplyr))
cp <- read.csv("data/coupon_test.csv")

cat(sprintf("P(at least one p < 0.05 in 20 independent tests, all nulls true): %.1f%%\n",
            100 * (1 - 0.95^20)))

# Simulation truth: base 0.06 lapsed / 0.22 active, coupon adds
# 0.05 to lapsed and 0 to active, additively on the probability scale.
# Region and age are assigned independently, so every cell has the same
# expected lapsed share (0.30), base rate, and lift.
p0 <- 0.30 * 0.06 + 0.70 * 0.22
p1 <- 0.30 * 0.11 + 0.70 * 0.22
cat(sprintf("Expected cell rates: no coupon %.3f, coupon %.3f, lift %.1f points\n",
            p0, p1, 100 * (p1 - p0)))
cat(sprintf("Expected cell effect on log-odds scale: %.3f (same in every cell)\n",
            qlogis(p1) - qlogis(p0)))

n_arm <- nrow(cp) / 20 / 2
pw <- power.prop.test(n = n_arm, p1 = p0, p2 = p1, sig.level = 0.05)$power
cat(sprintf("Per-cell power with about %.0f customers per arm: %.1f%%\n", n_arm, 100 * pw))
cat(sprintf("Expected number of cells with p < 0.05: %.1f of 20\n", 20 * pw))

# Observed check: the cells' base rates and lapsed shares
cs <- cp %>% mutate(cell = paste(region, age_group)) %>% group_by(cell) %>%
  summarise(lapsed_share = mean(lapsed), base_rate = mean(bought[coupon == 0]), .groups = "drop")
cat(sprintf("Observed lapsed share across cells: %.3f to %.3f\n", min(cs$lapsed_share), max(cs$lapsed_share)))
cat(sprintf("Observed no-coupon rate across cells: %.3f to %.3f\n", min(cs$base_rate), max(cs$base_rate)))

# The same heterogeneity test on the probability (percentage-point) scale
cp$cell <- paste(cp$region, cp$age_group)
l0 <- lm(bought ~ coupon + cell, data = cp)
l1 <- lm(bought ~ coupon * cell, data = cp)
a <- anova(l0, l1)
cat(sprintf("Probability-scale test of differing lifts: F = %.2f on %d and %d df, p = %.3f\n",
            a$F[2], a$Df[2], a$Res.Df[2], a$`Pr(>F)`[2]))
