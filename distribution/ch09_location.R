# Chapter 9: where to put Wexcombe's distribution centers.
# Run from inside the ch09 folder:  Rscript ch09_location.R
source("ch09_functions.R")
cities <- read.csv("data/cities.csv")
W <- sum(cities$truckloads)
cost_per_mile <- 3.00   # dollars per truckload per straight-line mile (assumed)
dc_fixed <- 5.6e6       # annual fixed cost of a second center (assumed)
annual <- function(mean_miles) mean_miles * W * 52 * cost_per_mile

# ---- center of gravity ----
cog <- c(sum(cities$truckloads * cities$lat), sum(cities$truckloads * cities$lon)) / W
cat(sprintf("Center of gravity: %.2f, %.2f  mean miles %.1f\n",
            cog[1], cog[2], total_dist(cog, cities) / W))

# ---- one center, great-circle distance ----
one <- optim(cog, total_dist, cities = cities)
cat(sprintf("Best single site: %.2f, %.2f  mean miles %.1f\n",
            one$par[1], one$par[2], one$value / W))

# check against a fine grid (the known answer for this data)
grid <- expand.grid(lat = seq(30, 44, by = 0.02), lon = seq(-104, -88, by = 0.02))
grid$tot <- apply(grid, 1, function(g) total_dist(g, cities))
gbest <- grid[which.min(grid$tot), ]
cat(sprintf("Grid check:       %.2f, %.2f  mean miles %.1f\n",
            gbest$lat, gbest$lon, gbest$tot / W))

# ---- the flat-earth version ----
one_f <- optim(cog, total_dist, cities = cities, dist = flat_miles)
cat(sprintf("Flat-earth site:  %.2f, %.2f  flat mean %.1f  true mean %.1f\n",
            one_f$par[1], one_f$par[2], one_f$value / W, total_dist(one_f$par, cities) / W))
cat(sprintf("Distance between the two sites: %.0f miles\n",
            gc_miles(one$par[1], one$par[2], one_f$par[1], one_f$par[2])))

# ---- two centers: multistart ----
multistart2 <- function(dist, n = 40, seed = 92) {
  set.seed(seed)
  out <- t(replicate(n, {
    st <- c(runif(1, 28, 46), runif(1, -122, -75), runif(1, 28, 46), runif(1, -122, -75))
    o <- optim(st, total_dist2, cities = cities, dist = dist, control = list(maxit = 4000))
    c(o$par, o$value / W)
  }))
  out[order(out[, 5]), ]
}
two   <- multistart2(gc_miles)
two_f <- multistart2(flat_miles)
b  <- two[1, ];  bf <- two_f[1, ]
cat(sprintf("Two sites (great circle): %.2f,%.2f and %.2f,%.2f  mean %.1f\n", b[1], b[2], b[3], b[4], b[5]))
cat(sprintf("Two sites (flat):         %.2f,%.2f and %.2f,%.2f  flat mean %.1f  true mean %.1f\n",
            bf[1], bf[2], bf[3], bf[4], bf[5], total_dist2(bf[1:4], cities) / W))

# ---- the business case for a second center ----
sav_true <- annual(one$value / W) - annual(b[5])
sav_flat <- annual(one_f$value / W) - annual(bf[5])
cat(sprintf("Annual trucking, one center:  flat $%.2fM  true $%.2fM\n",
            annual(one_f$value / W) / 1e6, annual(one$value / W) / 1e6))
cat(sprintf("Annual trucking, two centers: flat $%.2fM  true $%.2fM\n",
            annual(bf[5]) / 1e6, annual(b[5]) / 1e6))
cat(sprintf("Savings from a second center: flat $%.2fM  true $%.2fM  fixed cost $%.2fM\n",
            sav_flat / 1e6, sav_true / 1e6, dc_fixed / 1e6))
cat(sprintf("Net gain: flat $%.2fM  true $%.2fM\n", (sav_flat - dc_fixed) / 1e6, (sav_true - dc_fixed) / 1e6))

# where the flat formula errs most: ratio flat / true for each city
r <- flat_miles(one$par[1], one$par[2], cities$lat, cities$lon) /
     gc_miles(one$par[1], one$par[2], cities$lat, cities$lon)
cat(sprintf("Flat/true distance ratio from the best site: min %.2f  median %.2f  max %.2f\n",
            min(r), median(r), max(r)))

# ---- three centers: local optima ----
set.seed(93)
three <- t(replicate(40, {
  st <- c(rbind(runif(3, 28, 46), runif(3, -122, -75)))
  f <- function(p) {
    d <- sapply(1:3, function(j) gc_miles(p[2*j-1], p[2*j], cities$lat, cities$lon))
    sum(cities$truckloads * apply(d, 1, min))
  }
  o <- optim(st, f, control = list(maxit = 6000))
  c(o$par, o$value / W)
}))
cat("Three centers, mean miles from 40 starts (rounded, count):\n")
print(table(round(three[, 7])))
best3 <- three[which.min(three[, 7]), ]
cat(sprintf("Best three: %.2f,%.2f  %.2f,%.2f  %.2f,%.2f  mean %.1f\n",
            best3[1], best3[2], best3[3], best3[4], best3[5], best3[6], best3[7]))
saveRDS(list(one = one, one_f = one_f, two = two, two_f = two_f, three = three, cog = cog, gbest = gbest),
        "data/location_results.rds")

# ---- reproduce the opening analysis (flat formula) as the assistant first reported it ----
cat("\n-- Opening analysis, flat formula --\n")
cat(sprintf("Two sites: %.2f,%.2f and %.2f,%.2f  mean %.1f\n", bf[1], bf[2], bf[3], bf[4], bf[5]))
cat(sprintf("Annual trucking, one center:  $%.2fM\n", annual(one_f$value / W) / 1e6))
cat(sprintf("Annual trucking, two centers: $%.2fM\n", annual(bf[5]) / 1e6))
cat(sprintf("Savings from a second center: $%.2fM  fixed cost $%.2fM\n", sav_flat / 1e6, dc_fixed / 1e6))
cat(sprintf("Net gain: $%.2fM\n", (sav_flat - dc_fixed) / 1e6))
money <- function(x) ifelse(x < 0, sprintf("-$%.2fM", -x / 1e6), sprintf("$%.2fM", x / 1e6))
cat("\n-- Side by side --\n")
cat(sprintf("%-28s %12s %14s\n", "", "flat formula", "great circle"))
cat(sprintf("%-28s %12s %14s\n", "One center, per year", sprintf("$%.2fM", annual(one_f$value / W) / 1e6), sprintf("$%.2fM", annual(one$value / W) / 1e6)))
cat(sprintf("%-28s %12s %14s\n", "Two centers, per year", sprintf("$%.2fM", annual(bf[5]) / 1e6), sprintf("$%.2fM", annual(b[5]) / 1e6)))
cat(sprintf("%-28s %12s %14s\n", "Savings from second center", sprintf("$%.2fM", sav_flat / 1e6), sprintf("$%.2fM", sav_true / 1e6)))
cat(sprintf("%-28s %12s %14s\n", "Net gain after $5.6M cost", money(sav_flat - dc_fixed), money(sav_true - dc_fixed)))
cat("Two-center results by start (rounded mean miles):\n"); print(table(round(two[, 5])))
cat(sprintf("\nTwo-center starts reaching the best answer (great circle): %d of %d\n",
            sum(abs(two[, 5] - two[1, 5]) < 0.5), nrow(two)))
cat(sprintf("Test pair New York-Los Angeles: great circle %.0f  flat %.0f\n",
            gc_miles(40.6667, -73.9333, 34.0167, -118.4167), flat_miles(40.6667, -73.9333, 34.0167, -118.4167)))
