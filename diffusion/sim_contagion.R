# Simulate adoption of a premium plan on a fictional fitness app (Stridewell)
# in a friendship network built with homophily. Two worlds with known truth:
#   world A: no contagion (adoption depends only on each user's own enthusiasm)
#   world B: real contagion (a friend's adoption raises the weekly adoption odds)
# Run from inside the diffusion folder.
suppressMessages(library(igraph))
set.seed(1103)

n_users <- 3000
weeks <- 20
enthusiasm <- rnorm(n_users)          # latent trait; the app sees only a proxy

# homophily: most friendships form between users with similar enthusiasm
ord <- order(enthusiasm)
rank_of <- integer(n_users); rank_of[ord] <- seq_len(n_users)
edges <- do.call(rbind, lapply(seq_len(n_users), function(i) {
  k <- 5
  near <- rbinom(1, k, 0.8)
  r <- rank_of[i]
  pool <- ord[pmax(1, r - 40):pmin(n_users, r + 40)]
  pool <- setdiff(pool, i)
  friends <- c(sample(pool, near), sample(setdiff(seq_len(n_users), i), k - near))
  cbind(i, friends)
}))
g <- simplify(graph_from_edgelist(edges, directed = FALSE))
adj <- as_adj_list(g)

simulate_world <- function(contagion_logodds, seed) {
  set.seed(seed)
  adopt_week <- rep(NA_integer_, n_users)
  for (w in seq_len(weeks)) {
    at_risk <- which(is.na(adopt_week))
    friend_adopted <- vapply(at_risk, function(i) {
      f <- adj[[i]]; any(!is.na(adopt_week[f]) & adopt_week[f] < w)
    }, logical(1))
    lin <- -5.2 + 0.9 * enthusiasm[at_risk] + contagion_logodds * friend_adopted
    adopt_now <- runif(length(at_risk)) < plogis(lin)
    adopt_week[at_risk[adopt_now]] <- w
  }
  adopt_week
}

world_a <- simulate_world(0, 21)
world_b <- simulate_world(0.8, 36)

# the app records a noisy proxy of enthusiasm: workouts logged before launch
workouts_before <- rpois(n_users, exp(1.6 + 0.5 * enthusiasm))

users <- data.frame(user_id = seq_len(n_users), workouts_before = workouts_before,
                    adopt_week_a = world_a, adopt_week_b = world_b)
dir.create("data", showWarnings = FALSE)
write.csv(users, "data/stridewell_users.csv", row.names = FALSE)
write.csv(as_edgelist(g), "data/stridewell_friendships.csv", row.names = FALSE)
write.csv(data.frame(world = c("A", "B"), true_contagion_logodds = c(0, 0.8),
                     enthusiasm_coef = 0.9),
          "data/stridewell_truth.csv", row.names = FALSE)
cat("Users:", n_users, " Friendships:", ecount(g),
    " Mean friends:", round(mean(degree(g)), 1), "\n")
cat("Adopted by week 20, world A:", sum(!is.na(world_a)),
    " world B:", sum(!is.na(world_b)), "\n")
cat("Correlation of enthusiasm between friends:",
    round(cor(enthusiasm[as_edgelist(g)[, 1]], enthusiasm[as_edgelist(g)[, 2]]), 2), "\n")
saveRDS(list(enthusiasm = enthusiasm), "data/stridewell_latent.rds")
