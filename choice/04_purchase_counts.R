# 04_purchase_counts.R
# How often households buy: Poisson versus negative binomial (NBD) models of
# year-2 purchase counts, and the reach of a four-week promotion.
# Run from inside the choice folder.

library(MASS)
pu <- read.csv("data/purchases.csv")
hh <- read.csv("data/households.csv")
y2 <- pu[pu$week > 52, ]
counts <- as.numeric(table(factor(y2$household_id, levels = hh$household_id)))
cat("Households:", length(counts), " mean purchases in year 2:", round(mean(counts), 2),
    " variance:", round(var(counts), 1), "\n")

# Poisson: one rate for everyone
mu <- mean(counts)
# NBD: rates vary across households following a gamma distribution
nb <- glm.nb(counts ~ 1)
r  <- nb$theta
cat(sprintf("NBD fit: mean %.2f, shape r %.3f (standard error %.3f)\n", exp(coef(nb)), r, nb$SE.theta))

bins <- c(0:9, 10)  # last bin = 10 or more
obs <- sapply(0:9, function(k) mean(counts == k)); obs <- c(obs, mean(counts >= 10))
poi <- c(dpois(0:9, mu), ppois(9, mu, lower.tail = FALSE))
nbd <- c(dnbinom(0:9, size = r, mu = mu), pnbinom(9, size = r, mu = mu, lower.tail = FALSE))
tab <- data.frame(purchases = c(0:9, "10+"), observed = round(obs, 3),
                  poisson = round(poi, 3), nbd = round(nbd, 3))
print(tab, row.names = FALSE)

# Reach of a four-week promotion (weeks 53-56): share of households buying at least once
mu4 <- mu * 4 / 52
actual4 <- mean(as.numeric(table(factor(pu$household_id[pu$week %in% 53:56], levels = hh$household_id))) > 0)
cat(sprintf("\nShare of households buying in a four-week window:\n  Poisson %.1f%%   NBD %.1f%%   Actual (weeks 53-56) %.1f%%\n",
            100 * (1 - exp(-mu4)), 100 * (1 - (1 + mu4 / r)^(-r)), 100 * actual4))
cat(sprintf("Households reached by a four-week promotion, per 100,000 category buyers:\n  Poisson %.0f   NBD %.0f\n",
            1e5 * (1 - exp(-mu4)), 1e5 * (1 - (1 + mu4 / r)^(-r))))

# Heavy buyers: share of purchases made by the top 20 percent of households
top <- sort(counts, decreasing = TRUE)[1:round(0.2 * length(counts))]
cat(sprintf("\nTop 20%% of households make %.1f%% of year-2 purchases\n", 100 * sum(top) / sum(counts)))

# Figure 3.1
png("figures/fig3_1_purchase_counts.png", width = 1600, height = 900, res = 200)
m <- rbind(obs, poi, nbd)
barplot(m, beside = TRUE, names.arg = c(0:9, "10+"), col = c("grey30", "grey65", "white"),
        xlab = "Purchases in year 2", ylab = "Share of households",
        legend.text = c("Observed", "Poisson", "Negative binomial"),
        args.legend = list(x = "topright", bty = "n"))
dev.off()
