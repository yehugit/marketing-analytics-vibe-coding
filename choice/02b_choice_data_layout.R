# 02b_choice_data_layout.R
# What one row must be for a choice model: one row per brand per purchase
# occasion, with the price and promotion each brand had that week and whether
# the household could have chosen it. Also: why purchase counts need the
# households that bought nothing.
# Run from inside the choice folder.

source("choice_helpers.R")
suppressMessages(library(MASS))
d  <- load_panel()
pu <- d$purchases
y2 <- pu[pu$week > 52 & !is.na(pu$last_brand), ]

# ---- one purchase occasion, as purchases.csv records it ----
ex <- y2[y2$household_id == 1, ][1, c("household_id", "week", "brand", "price_paid")]
cat("One row of purchases.csv:\n"); print(ex, row.names = FALSE)

# ---- the same occasion in the long layout a choice model needs ----
wk <- d$prices[d$prices$week == ex$week, ]
hv <- d$households[d$households$household_id == ex$household_id, ]
long <- data.frame(household_id = ex$household_id, week = ex$week,
                   brand = wk$brand, price = wk$price, promo = wk$promo,
                   chosen = as.integer(wk$brand == ex$brand),
                   viewed_page = as.integer(unlist(hv[1, c("viewed_tallow_creek", "viewed_northmoor",
                                                         "viewed_pinebarrow", "viewed_saltcrest")])))
long <- long[match(brands, long$brand), ]
cat("\nThe same occasion, one row per brand:\n"); print(long, row.names = FALSE)
cat("\nYear-2 occasions:", nrow(y2), " rows in the long layout:", 4 * nrow(y2), "\n")

# ---- purchase counts: households with no purchases are not in purchases.csv ----
yr2 <- pu[pu$week > 52, ]
all_counts <- tabulate(match(yr2$household_id, d$households$household_id), nbins = nrow(d$households))
buyers_only <- all_counts[all_counts > 0]
cat("\nHouseholds in households.csv:", length(all_counts),
    " households with a year-2 purchase:", length(buyers_only),
    " households with none:", sum(all_counts == 0), "\n")
nb_all <- glm.nb(all_counts ~ 1); nb_buy <- glm.nb(buyers_only ~ 1)
mu4_all <- mean(all_counts) * 4 / 52; mu4_buy <- mean(buyers_only) * 4 / 52
reach <- function(r, mu) 1 - (r / (r + mu))^r
cat(sprintf("All households:  mean %.2f, shape r %.3f, four-week reach %.1f%%\n",
            mean(all_counts), nb_all$theta, 100 * reach(nb_all$theta, mu4_all)))
cat(sprintf("Buyers only:     mean %.2f, shape r %.3f, four-week reach %.1f%%\n",
            mean(buyers_only), nb_buy$theta, 100 * reach(nb_buy$theta, mu4_buy)))
