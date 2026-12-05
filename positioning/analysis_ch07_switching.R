# Chapter 7: market structure from brand switching. Run sim_ch07_switching.R first.
suppressPackageStartupMessages({library(dplyr)})
options(width = 100)
purch <- read.csv("data/purchases.csv")
truth <- read.csv("data/true_positions.csv")
brands <- truth$brand
true_d <- dist(truth[, c("wholesome", "premium")])

# Consecutive purchases by the same household
sw <- purch %>% arrange(household_id, trip) %>% group_by(household_id) %>%
  mutate(next_brand = lead(brand)) %>% ungroup() %>% filter(!is.na(next_brand))
cat("Transitions:", nrow(sw), " repeat share:", round(mean(sw$brand == sw$next_brand), 3), "\n")
N <- table(factor(sw$brand, brands), factor(sw$next_brand, brands))
N <- unclass(N); attr(N, "class") <- NULL
cat("\n=== Switching counts (row = from, column = to), repeats on diagonal ===\n")
print(N)
S <- N; diag(S) <- 0
cat("\nMarket shares of purchases:\n")
print(round(prop.table(table(factor(purch$brand, brands))), 3))

# ---- First map: raw switching counts as similarity ----
sym_raw <- S + t(S)
d_raw <- max(sym_raw) - sym_raw; diag(d_raw) <- 0
map_raw <- cmdscale(as.dist(d_raw), k = 2)
cat("\nRaw-count map: correlation of map distances with true distances:",
    round(cor(dist(map_raw), true_d), 3), "\n")
share_vec <- as.numeric(prop.table(table(factor(purch$brand, brands))))
cat("Raw-count map: correlation of distance from center with brand share:",
    round(cor(sqrt(rowSums(map_raw^2)), share_vec), 3), "\n")
cat("Raw-count map coordinates:\n"); print(round(map_raw, 1))
top <- which(sym_raw == max(sym_raw), arr.ind = TRUE)[1, ]
cat("Most frequent switching pair (raw):", brands[top[1]], "-", brands[top[2]],
    sym_raw[top[1], top[2]], " true distance",
    round(as.matrix(true_d)[top[1], top[2]], 2), "\n")

# ---- Second map: switching relative to what brand sizes predict ----
out_tot <- rowSums(S); in_tot <- colSums(S); tot <- sum(S)
E <- outer(out_tot, in_tot) / tot        # expected switching if brands were interchangeable
L <- S / E; diag(L) <- NA
Ls <- (L + t(L)) / 2
cat("\n=== Switching index: observed / expected (1 = as size predicts) ===\n")
print(round(Ls, 2))
d_lift <- -log(Ls); diag(d_lift) <- 0
d_lift <- d_lift - min(d_lift[upper.tri(d_lift)])   # shift so the closest pair is 0 apart
diag(d_lift) <- 0
map_lift <- cmdscale(as.dist(d_lift), k = 2, eig = TRUE)
cat("Index map: goodness of fit", round(map_lift$GOF, 3), "\n")
cat("Index map: correlation of map distances with true distances:",
    round(cor(dist(map_lift$points), true_d), 3), "\n")
cat("Index map: correlation of distance from center with share:",
    round(cor(sqrt(rowSums(map_lift$points^2)), share_vec), 3), "\n")
cat("Correlation of -log(index) with true distance (pairs):",
    round(cor(-log(Ls[upper.tri(Ls)]), as.matrix(true_d)[upper.tri(Ls)]), 3), "\n")

# Which brands compete most with Tidewick?
tw <- "Tidewick"
cmp <- data.frame(brand = brands, raw_switches = sym_raw[tw, ], index = round(Ls[tw, ], 2),
                  true_distance = round(as.matrix(true_d)[match(tw, brands), ], 2))
cmp <- cmp[cmp$brand != tw, ]
cat("\nTidewick's competitors by raw switching and by index:\n")
print(cmp[order(-cmp$raw_switches), ], row.names = FALSE)

# Figure
dir.create("figures", showWarnings = FALSE)
png("figures/fig7_3_switching_maps_r.png", width = 2400, height = 1100, res = 300)
par(mfrow = c(1, 2), mar = c(3, 3, 2, 1))
plot(map_raw, type = "n", main = "Raw switching counts", xlab = "", ylab = "", cex.main = 0.9)
text(map_raw, brands, cex = 0.7)
plot(map_lift$points, type = "n", main = "Switching relative to size", xlab = "", ylab = "", cex.main = 0.9)
text(map_lift$points, brands, cex = 0.7)
dev.off()

# ---- Nearest competitor of each brand: raw counts versus index versus truth ----
TD <- as.matrix(true_d); dimnames(TD) <- list(brands, brands)
nn <- data.frame(brand = brands,
  true_nearest = sapply(1:8, function(i) brands[-i][which.min(TD[i, -i])]),
  raw_top      = sapply(1:8, function(i) brands[-i][which.max(sym_raw[i, -i])]),
  index_top    = sapply(1:8, function(i) brands[-i][which.max(Ls[i, -i])]))
cat("\nClosest competitor of each brand:\n"); print(nn, row.names = FALSE)
cat("Correct: raw", sum(nn$raw_top == nn$true_nearest), "of 8; index",
    sum(nn$index_top == nn$true_nearest), "of 8\n")
r_raw <- sapply(1:8, function(i) cor(sym_raw[i, -i], -TD[i, -i], method = "spearman"))
r_idx <- sapply(1:8, function(i) cor(Ls[i, -i], -TD[i, -i], method = "spearman"))
cat("Average rank correlation of competitor ordering with true closeness: raw",
    round(mean(r_raw), 2), "; index", round(mean(r_idx), 2), "\n")
