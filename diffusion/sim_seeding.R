# Seeding a referral campaign in a network with hubs. Compare random seeds,
# hubs (most friends), and bridges (highest betweenness). Known truth: every
# friendship passes the offer on with the same probability, whoever the sender.
# Run from inside the diffusion folder.
suppressMessages(library(igraph))
set.seed(1104)

n <- 5000
g <- sample_pa(n, m = 3, directed = FALSE)
deg <- degree(g)
btw <- betweenness(g)
adj <- as_adj_list(g)

n_seeds <- 50
pass_prob <- 0.05      # chance a new adopter converts each friend (once)
organic <- 0.0015      # weekly chance of adopting with no referral
weeks <- 12

run_campaign <- function(seeds) {
  adopted <- rep(FALSE, n); week_adopted <- rep(NA_integer_, n)
  adopted[seeds] <- TRUE; week_adopted[seeds] <- 0
  newly <- seeds
  for (w in seq_len(weeks)) {
    tries <- unlist(adj[newly], use.names = FALSE)
    hit <- tries[runif(length(tries)) < pass_prob]
    org <- which(!adopted & runif(n) < organic)
    new_now <- setdiff(unique(c(hit, org)), which(adopted))
    adopted[new_now] <- TRUE; week_adopted[new_now] <- w
    newly <- new_now
  }
  adopted
}

strategies <- list(
  random  = function() sample(n, n_seeds),
  hubs    = function() order(-deg)[1:n_seeds],
  bridges = function() order(-btw)[1:n_seeds]
)

runs <- 200
baseline <- replicate(runs, sum(run_campaign(integer(0))))
res <- lapply(names(strategies), function(s) {
  r <- replicate(runs, {
    seeds <- strategies[[s]]()
    a <- run_campaign(seeds)
    friend_lists <- adj[seeds]
    # the dashboard metric: for each seed, count friends who adopted; then add up
    dash <- sum(vapply(friend_lists, function(f) sum(a[f]), numeric(1)))
    c(total = sum(a), dashboard = dash,
      seed_friends = sum(lengths(friend_lists)),
      unique_friends = length(unique(unlist(friend_lists))))
  })
  data.frame(strategy = s,
             mean_seed_friends = round(mean(r["seed_friends", ])),
             mean_unique_friends = round(mean(r["unique_friends", ])),
             dashboard_adopting_friends = round(mean(r["dashboard", ])),
             total_adopters = round(mean(r["total", ])),
             incremental_adopters = round(mean(r["total", ]) - mean(baseline)))
})
res <- do.call(rbind, res)
cat("Mean adopters with no seeding:", round(mean(baseline)), "\n\n")
print(res)

# cost per incremental adopter if seeds are paid 0.50 dollars per friend plus 20 dollars each
res$seed_cost <- round(n_seeds * 20 + 0.5 * res$mean_seed_friends)
res$cost_per_incremental <- round(res$seed_cost / res$incremental_adopters, 2)
cat("\n")
print(res[, c("strategy", "seed_cost", "incremental_adopters", "cost_per_incremental")])
dir.create("data", showWarnings = FALSE)
write.csv(res, "data/seeding_results_r.csv", row.names = FALSE)  # R draws; the chapter reports the Python data/seeding_results.csv
write.csv(as_edgelist(g), "data/referral_network.csv", row.names = FALSE)
