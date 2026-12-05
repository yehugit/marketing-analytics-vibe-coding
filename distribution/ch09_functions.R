# Shared functions for Chapter 9. Plain ASCII only.
# Great-circle (haversine) distance in miles; inputs in degrees.
gc_miles <- function(lat1, lon1, lat2, lon2) {
  r <- pi / 180
  a <- sin((lat2 - lat1) * r / 2)^2 +
       cos(lat1 * r) * cos(lat2 * r) * sin((lon2 - lon1) * r / 2)^2
  2 * 3958.8 * asin(pmin(1, sqrt(a)))
}
# Flat-earth distance: treats degrees of latitude and longitude as equal squares
flat_miles <- function(lat1, lon1, lat2, lon2) {
  69 * sqrt((lat2 - lat1)^2 + (lon2 - lon1)^2)
}
# Total weighted distance from one site p = c(lat, lon) to all cities
total_dist <- function(p, cities, dist = gc_miles) {
  sum(cities$truckloads * dist(p[1], p[2], cities$lat, cities$lon))
}
# Two sites p = c(lat1, lon1, lat2, lon2); each city served by the nearer one
total_dist2 <- function(p, cities, dist = gc_miles) {
  d1 <- dist(p[1], p[2], cities$lat, cities$lon)
  d2 <- dist(p[3], p[4], cities$lat, cities$lon)
  sum(cities$truckloads * pmin(d1, d2))
}

# ---- routing helpers ----
tour_len <- function(t, D) sum(D[cbind(t, c(t[-1], t[1]))])

# ---- nearest neighbor from home (city 1) ----
nearest_neighbor <- function(D, start = 1) {
  t <- start; left <- setdiff(seq_len(nrow(D)), start)
  while (length(left) > 0) {
    nxt <- left[which.min(D[t[length(t)], left])]
    t <- c(t, nxt); left <- setdiff(left, nxt)
  }
  t
}
# ---- 2-opt: reverse a stretch whenever that shortens the tour ----
two_opt <- function(t, D) {
  improved <- TRUE
  while (improved) {
    improved <- FALSE
    for (i in 2:(length(t) - 1)) for (k in (i + 1):length(t)) {
      a <- t[i - 1]; b <- t[i]; c <- t[k]; d <- if (k == length(t)) t[1] else t[k + 1]
      if (D[a, c] + D[b, d] < D[a, b] + D[c, d] - 1e-9) {
        t[i:k] <- rev(t[i:k]); improved <- TRUE
      }
    }
  }
  t
}
# ---- exact answer by dynamic programming (Held-Karp), feasible for small n ----
held_karp <- function(D) {
  m <- nrow(D) - 1                       # cities other than home (index 1)
  nset <- 2^m
  C <- matrix(Inf, nset, m); P <- matrix(NA_integer_, nset, m)
  for (k in 1:m) C[bitwShiftL(1L, k - 1) + 1, k] <- D[1, k + 1]
  for (s in 1:(nset - 1)) {
    members <- which(bitwAnd(s, bitwShiftL(1L, 0:(m - 1))) > 0)
    if (length(members) < 2) next
    for (k in members) {
      prev <- bitwXor(s, bitwShiftL(1L, k - 1))
      cand <- C[prev + 1, members[members != k]] + D[members[members != k] + 1, k + 1]
      j <- which.min(cand)
      C[s + 1, k] <- cand[j]; P[s + 1, k] <- members[members != k][j]
    }
  }
  full <- nset - 1
  last <- which.min(C[full + 1, ] + D[2:(m + 1), 1])
  best <- C[full + 1, last] + D[last + 1, 1]
  path <- integer(0); s <- full; k <- last
  while (!is.na(k)) { path <- c(k, path); pk <- P[s + 1, k]; s <- bitwXor(s, bitwShiftL(1L, k - 1)); k <- pk }
  list(length = best, tour = c(1, path + 1))
}


# ---- sales call helpers ----
resp <- function(k, low, high, shape, half) low + (high - low) * k^shape / (half + k^shape)
fit_one <- function(d) {
  st <- list(low = min(d$margin), high = max(d$margin) * 1.05, shape = 1.5, half = 5)
  nls(margin ~ resp(calls, low, high, shape, half), data = d, start = st,
      algorithm = "port", lower = c(0, 0, 0.3, 0.05), upper = c(1e6, 1e6, 5, 500))
}
best_plan <- function(tab, budget, kmax = nrow(tab) - 1) {
  m <- ncol(tab); V <- matrix(-Inf, m + 1, budget + 1); V[1, ] <- 0
  choice <- matrix(NA, m, budget + 1)
  for (j in 1:m) for (b in 0:budget) {
    ks <- 0:min(kmax, b)
    vals <- tab[ks + 1, j] + V[j, b - ks + 1]
    V[j + 1, b + 1] <- max(vals); choice[j, b + 1] <- ks[which.max(vals)]
  }
  plan <- integer(m); b <- budget
  for (j in m:1) { plan[j] <- choice[j, b + 1]; b <- b - plan[j] }
  plan
}
value <- function(plan, tab) sum(tab[cbind(plan + 1, seq_along(plan))])

# one call at a time to the account whose next call adds the most
greedy_plan <- function(tab, budget, kmax = nrow(tab) - 1) {
  plan <- rep(0L, ncol(tab))
  for (b in seq_len(budget)) {
    gain <- sapply(seq_along(plan), function(j)
      if (plan[j] >= kmax) -Inf else tab[plan[j] + 2, j] - tab[plan[j] + 1, j])
    j <- which.max(gain); plan[j] <- plan[j] + 1L
  }
  plan
}
