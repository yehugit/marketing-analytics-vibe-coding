# Is adoption contagious on Stridewell? Person-week logit models in two
# simulated worlds with known truth. Run from inside the diffusion folder.
users <- read.csv("data/stridewell_users.csv")
edges <- read.csv("data/stridewell_friendships.csv")
truth <- read.csv("data/stridewell_truth.csv")
latent <- readRDS("data/stridewell_latent.rds")$enthusiasm
n <- nrow(users); weeks <- 20

nbrs <- split(c(edges[, 2], edges[, 1]), c(edges[, 1], edges[, 2]))

person_weeks <- function(adopt_week) {
  rows <- vector("list", weeks)
  for (w in seq_len(weeks)) {
    at_risk <- which(is.na(adopt_week) | adopt_week >= w)
    fa <- vapply(at_risk, function(i) {
      f <- nbrs[[as.character(i)]]
      any(!is.na(adopt_week[f]) & adopt_week[f] < w)
    }, logical(1))
    rows[[w]] <- data.frame(user = at_risk, week = w, friend_adopted = fa,
                            adopted = !is.na(adopt_week[at_risk]) & adopt_week[at_risk] == w)
  }
  pw <- do.call(rbind, rows)
  pw$log_workouts <- log1p(users$workouts_before[pw$user])
  pw$enthusiasm <- latent[pw$user]
  pw
}

fit_world <- function(adopt_week, label) {
  pw <- person_weeks(adopt_week)
  m1 <- glm(adopted ~ friend_adopted, family = binomial, data = pw)
  m2 <- glm(adopted ~ friend_adopted + log_workouts, family = binomial, data = pw)
  m3 <- glm(adopted ~ friend_adopted + enthusiasm, family = binomial, data = pw)
  get <- function(m) coef(summary(m))["friend_adoptedTRUE", c("Estimate", "Std. Error")]
  out <- rbind(naive = get(m1), with_workouts = get(m2), with_true_trait = get(m3))
  out <- data.frame(world = label, model = rownames(out),
                    log_odds = round(out[, 1], 3), se = round(out[, 2], 3),
                    odds_ratio = round(exp(out[, 1]), 2))
  rownames(out) <- NULL
  out
}

res <- rbind(fit_world(users$adopt_week_a, "A (no contagion)"),
             fit_world(users$adopt_week_b, "B (contagion)"))
print(res)
cat("\nTrue contagion log-odds: world A =", truth$true_contagion_logodds[1],
    " world B =", truth$true_contagion_logodds[2], "\n")
write.csv(res, "data/contagion_estimates.csv", row.names = FALSE)

# Weekly adoption rate for users with and without an adopting friend (world A)
pw_a <- person_weeks(users$adopt_week_a)
rates <- aggregate(adopted ~ friend_adopted, data = pw_a, FUN = mean)
rates$adopted <- round(100 * rates$adopted, 2)
names(rates)[2] <- "weekly_adoption_pct"
cat("\nWorld A, weekly adoption rate (percent):\n")
print(rates)
