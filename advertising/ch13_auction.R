# Chapter 13: a generalized second-price auction for one search keyword
# Run from this folder. All advertisers are fictional; numbers are illustrative.
ads <- data.frame(
  advertiser = c("Mossgrove", "Rival A", "Rival B", "Rival C", "Rival D"),
  value   = c(1.05, 1.40, 0.90, 0.70, 0.50),   # value of a click, $
  quality = c(7, 7, 8, 5, 6))                  # quality score, 1 to 10
ctr <- c(0.080, 0.050, 0.025)                  # clicks per search, slots 1-3
reserve <- 0.05

run_gsp <- function(bids, quality) {
  rank_score <- bids * quality
  o <- order(rank_score, decreasing = TRUE)
  out <- data.frame(advertiser = ads$advertiser[o], bid = bids[o],
                    quality = quality[o], ad_rank = rank_score[o])
  out$slot <- ifelse(seq_len(nrow(out)) <= length(ctr), seq_len(nrow(out)), NA)
  nxt <- c(out$ad_rank[-1], 0)
  out$price <- ifelse(is.na(out$slot), NA,
                      pmax(nxt / out$quality, reserve) + 0.01)
  out$ctr <- ifelse(is.na(out$slot), 0, ctr[pmin(out$slot, 3)])
  out
}

profit_per_1000 <- function(res, who, value) {
  r <- res[res$advertiser == who, ]
  if (is.na(r$slot)) return(0)
  1000 * r$ctr * (value - r$price)
}

bids <- c(1.05, 1.20, 0.85, 0.65, 0.45)          # Mossgrove bids its value
res <- run_gsp(bids, ads$quality)
print(transform(res, ad_rank = round(ad_rank, 2), price = round(price, 2)), row.names = FALSE)
cat(sprintf("Mossgrove profit per 1,000 searches, bidding its value $1.05: $%.2f\n",
            profit_per_1000(res, "Mossgrove", 1.05)))

# Mossgrove's profit at other bids, holding the rivals' bids fixed
try_bids <- seq(0.40, 1.60, by = 0.05)
prof <- sapply(try_bids, function(b) {
  bb <- bids; bb[1] <- b
  r <- run_gsp(bb, ads$quality)
  c(slot = r$slot[r$advertiser == "Mossgrove"],
    profit = profit_per_1000(r, "Mossgrove", 1.05))
})
tab <- data.frame(bid = try_bids, slot = prof["slot", ], profit = round(prof["profit", ], 2))
print(tab[round(tab$bid, 2) %in% c(0.60, 0.70, 0.90, 0.95, 1.05, 1.25, 1.40), ], row.names = FALSE)
best <- tab[which.max(tab$profit), ]
cat(sprintf("Best bid on this grid: $%.2f (slot %d), profit $%.2f per 1,000 searches\n",
            best$bid, best$slot, best$profit))

# Effect of better ad quality on Mossgrove's price at the same bid of $0.70
b70 <- bids; b70[1] <- 0.70
q9 <- ads$quality; q9[1] <- 9
r7 <- run_gsp(b70, ads$quality); r9 <- run_gsp(b70, q9)
cat(sprintf("Bid $0.70: quality 7 -> slot %d at $%.2f per click; quality 9 -> slot %d at $%.2f per click\n",
            r7$slot[r7$advertiser == "Mossgrove"], r7$price[r7$advertiser == "Mossgrove"],
            r9$slot[r9$advertiser == "Mossgrove"], r9$price[r9$advertiser == "Mossgrove"]))
