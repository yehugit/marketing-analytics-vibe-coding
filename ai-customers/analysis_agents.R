# Chapter 20: what changes for a retailer when some shoppers delegate to AI agents.
# Five online retailers sell the same espresso grinder. Human shoppers check two
# retailers at random; agents check all five. Agents weigh price more heavily and,
# like the agents tested by Allouah et al. (2025), favor whatever is listed first.
# Run from this folder.
set.seed(2025)
n <- 20000
others <- c(B = 99, C = 105, D = 100, E = 102)
rating <- c(A = 4.5, B = 4.2, C = 4.6, D = 4.0, E = 4.4)
costA <- 80
gum <- function(k) -log(-log(matrix(runif(n * k), n, k)))
e_h <- gum(5); e_a <- gum(5)
consider <- t(replicate(n, sample(5, 2)))              # retailers each human checks
order_rand <- t(replicate(n, sample(5)))              # listing order each agent sees
pos_bonus_vec <- c(1.2, 0.5, 0.2, 0, 0)               # utility bonus by listed position

shareA <- function(pA, agent_share, A_first = FALSE) {
  pr <- c(A = pA, others)
  # humans
  uh <- matrix(-0.06 * pr + 0.6 * rating, n, 5, byrow = TRUE) + e_h
  mask <- matrix(-Inf, n, 5); mask[cbind(rep(1:n, 2), as.vector(consider))] <- 0
  ch <- max.col(uh + mask)
  # agents
  pos <- order_rand
  if (A_first) pos <- t(apply(order_rand, 1, function(o) c(1, setdiff(o, 1))))
  bonus <- matrix(0, n, 5)
  for (k in 1:5) bonus[cbind(1:n, pos[, k])] <- pos_bonus_vec[k]
  ua <- matrix(-0.30 * pr + 1.0 * rating, n, 5, byrow = TRUE) + bonus + 0.5 * e_a
  ca <- max.col(ua)
  is_agent <- (1:n) <= round(agent_share * n)
  mean(ifelse(is_agent, ca, ch) == 1)
}

grid <- seq(85, 115, by = 1)
res <- do.call(rbind, lapply(c(0, 0.25, 0.5, 0.75), function(s) {
  sh <- sapply(grid, shareA, agent_share = s)
  prof <- (grid - costA) * sh
  i100 <- which(grid == 100)
  el <- ((sh[i100 + 1] - sh[i100 - 1]) / sh[i100]) / (2 / 100)
  data.frame(agent_share = s, share_at_100 = sh[i100], elasticity_at_100 = el,
             best_price = grid[which.max(prof)], profit_per_shopper_at_best = max(prof),
             profit_per_shopper_at_100 = prof[i100])
}))
cat("---- Retailer A as the share of shoppers using agents rises ----\n")
print(res, digits = 3, row.names = FALSE)
saveRDS(res, "data/agent_results.rds")

cat("\n---- Listing position: half of shoppers use agents, A priced at $100 ----\n")
cat(sprintf("A's share with rotating listing order: %.3f\n", shareA(100, 0.5)))
cat(sprintf("A's share when A is always listed first: %.3f\n", shareA(100, 0.5, A_first = TRUE)))

# The planted check: elasticity estimated on last year's mostly human traffic,
# applied to this year's traffic in which half the shoppers use agents.
old <- res[res$agent_share == 0, ]; new <- res[res$agent_share == 0.5, ]
cat(sprintf("\nPrice chosen with last year's demand (no agents): $%d\n", old$best_price))
sh_new_at_old <- shareA(old$best_price, 0.5)
cat(sprintf("Profit per shopper this year at that price: %.2f; at the right price ($%d): %.2f\n",
            (old$best_price - costA) * sh_new_at_old, new$best_price, new$profit_per_shopper_at_best))
