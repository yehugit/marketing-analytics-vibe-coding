# Chapter 9: routing a Wexcombe sales representative.
# Run from inside the ch09 folder:  Rscript ch09_routing.R
source("ch09_functions.R")
cities <- read.csv("data/cities.csv")
stops <- c("Nashville", "Memphis", "Louisville", "Lexington", "Indianapolis", "Columbus",
           "Cleveland", "Detroit", "Chicago", "Atlanta", "Charlotte", "Raleigh", "New Orleans")
rt <- cities[match(stops, cities$city), c("city", "lat", "lon")]
write.csv(rt, "data/route_stops.csv", row.names = FALSE)
n <- nrow(rt)
D <- outer(seq_len(n), seq_len(n), function(i, j) gc_miles(rt$lat[i], rt$lon[i], rt$lat[j], rt$lon[j]))
nn <- nearest_neighbor(D)
nn2 <- two_opt(nn, D)
set.seed(94)
starts <- replicate(20, c(1, sample(2:n)), simplify = FALSE)
ms <- sapply(starts, function(t) tour_len(two_opt(t, D), D))
ex <- held_karp(D)
cat(sprintf("Nearest neighbor: %.0f miles\n  %s\n", tour_len(nn, D), paste(rt$city[nn], collapse = " > ")))
cat(sprintf("Nearest neighbor + 2-opt: %.0f miles\n  %s\n", tour_len(nn2, D), paste(rt$city[nn2], collapse = " > ")))
cat(sprintf("2-opt from 20 random tours: best %.0f  worst %.0f  share reaching best %.2f\n",
            min(ms), max(ms), mean(abs(ms - min(ms)) < 0.5)))
cat(sprintf("Exact (Held-Karp): %.0f miles\n  %s\n", ex$length, paste(rt$city[ex$tour], collapse = " > ")))
cat(sprintf("Nearest neighbor is %.1f%% longer than the shortest tour\n", 100 * (tour_len(nn, D) / ex$length - 1)))
cat(sprintf("Number of distinct tours: %s\n", format((factorial(n - 1)) / 2, big.mark = ",")))

# ---- all 49 cities: heuristic only ----
D49 <- outer(seq_len(nrow(cities)), seq_len(nrow(cities)),
             function(i, j) gc_miles(cities$lat[i], cities$lon[i], cities$lat[j], cities$lon[j]))
set.seed(95)
len49 <- sapply(1:30, function(r) tour_len(two_opt(c(1, sample(2:nrow(cities))), D49), D49))
cat(sprintf("49 cities, 2-opt from 30 random tours: best %.0f  median %.0f  worst %.0f  distinct answers %d\n",
            min(len49), median(len49), max(len49), length(unique(round(len49)))))
saveRDS(list(rt = rt, D = D, nn = nn, nn2 = nn2, ex = ex, ms = ms, len49 = len49), "data/routing_results.rds")
