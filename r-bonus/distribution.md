# Chapter 15. Distribution and Sales Force: Where and How Should We Sell?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

Every analysis in this chapter translates into R. The prompt asked the assistant to translate the whole script and print the same results, so that each number can be checked against the Python run and, where the simulation knows it, against the truth.

> **Prompt**
>
> Translate python/ch15_main.py into R: the warehouse searches, the routing heuristics and the exact tour, the response curves and the call plan, the store choice model, the sales force size, and the lead score. Print the same results as the Python script.

At the core of the translation are the location searches. The one-center search and the three-center multistart in R:

```r
cities <- read.csv("data/cities.csv")
W <- sum(cities$truckloads)
gc_miles <- function(lat1, lon1, lat2, lon2) {
  r <- pi / 180
  a <- sin((lat2 - lat1) * r / 2)^2 +
       cos(lat1 * r) * cos(lat2 * r) * sin((lon2 - lon1) * r / 2)^2
  2 * 3958.8 * asin(pmin(1, sqrt(a)))
}
total_dist <- function(p, dist = gc_miles)
  sum(cities$truckloads * dist(p[1], p[2], cities$lat, cities$lon))
total_dist3 <- function(p) {
  d <- sapply(1:3, function(j) gc_miles(p[2 * j - 1], p[2 * j], cities$lat, cities$lon))
  sum(cities$truckloads * apply(d, 1, min))
}

cog <- c(sum(cities$truckloads * cities$lat), sum(cities$truckloads * cities$lon)) / W
one <- optim(cog, total_dist)                      # Nelder-Mead, R's default
cat(sprintf("Best single site: %.2f, %.2f  mean miles %.1f\n", one$par[1], one$par[2], one$value / W))
set.seed(93)
three <- t(replicate(40, {
  st <- c(rbind(runif(3, 28, 46), runif(3, -122, -75)))
  o <- optim(st, total_dist3, control = list(maxit = 6000))
  c(o$par, o$value / W)
}))
table(round(three[, 7]))
```

It prints:

```text
Best single site: 36.77, -96.39  mean miles 869.4

327 328 329 330 332 333 337 345 355 361 376 380
 17   6   2   2   1   2   1   1   4   1   1   2
```

The full translation is r/ch15_translation.R. Table 15.2 sets its results beside the Python results shown in the chapter and the known answers.

Three of the Python numbers in the table appear earlier only in prose. This block prints them:

```python
print("Two-center starts within a mile of the best: %d of 40" % (np.abs(two_gc[:, 4] - two_gc[0, 4]) < 1).sum())
rng = np.random.default_rng(94)
ms = [tour_len(two_opt([0] + list(rng.permutation(np.arange(1, len(D)))), D), D) for _ in range(20)]
print("2-opt from 20 random tours reaching %.0f miles: %d" % (ex_len, (np.abs(np.array(ms) - ex_len) < 0.5).sum()))
print("Tallow and Rye at 8 calls, fitted curve: $%.0f" % resp(8, *est.loc["Tallow and Rye"]))
```

```text
Two-center starts within a mile of the best: 40 of 40
2-opt from 20 random tours reaching 2668 miles: 14
Tallow and Rye at 8 calls, fitted curve: $6762
```

**Table 15.2****.** Python, R, and the known answers for the chapter's location, routing, call allocation, store choice, sales force, and lead scoring problems.

| Quantity | Known answer | Python (chapter code) | R translation |
|---|---|---|---|
| Best single site (latitude, longitude) | 36.78, -96.38 (grid) | 36.77, -96.38 | 36.77, -96.39 |
| Mean miles per truckload at that site | 869.4 | 869.4 | 869.4 |
| Two-center starts within a mile of the best (of 40) | none | 40 | 39 |
| Three-center starts reaching 327.0 miles (of 40) | none | 31 | 17 |
| Different three-center stopping points | none | 6 | 12 |
| Nearest-neighbor tour (miles) | 2,966 | 2,966 | 2,966 |
| Tour after 2-opt (miles) | 2,668 (exact) | 2,668 | 2,668 |
| Random 2-opt starts reaching 2,668 miles (of 20) | none | 14 | 13 |
| Tallow and Rye margin at 8 calls | $6,566 (true curve) | $6,762 | $6,762 |
| Margin from calls, 40-call plan | $24,230 (best possible) | $24,053 | $24,053 |
| Huff distance decay | 2.0 | 1.998 | 1.998 |
| New store sales ($ millions a year) | 30.66 | 30.80 | 30.80 |
| Best sales force size (representatives) | 9 (true curves) | 9 | 9 |
| Lead score without meetings (auc column) | 0.717 (true probabilities) | 0.715 | 0.715 |

Wherever the computation has no random step and no search that can stop early, the two languages agree to every digit printed: the store choice likelihood, the lead score, whose coefficients agree to seven decimals, the call plan, the exact tour, the territory moves, and the sales force table. The response curves agree to the second decimal, and the plan built on them is identical. Three differences need explaining.

The first is what each language does with a broken distance function. Suppose the haversine function converts the differences in latitude and longitude to radians but passes the latitudes themselves to the cosine in degrees, a slip that is easy to make in either language. The cosine of 36 radians is a meaningless number that is negative for some cities, the square root of a negative number is not a number, and 29 percent of the cities get a missing distance at the starting point. R's optimizer stops at once with the error "function cannot be evaluated at initial parameters." Python's optimizer raises no error. It runs until it reaches its limit on function evaluations and returns the starting point, the center of gravity, with the flag success=False. A script that printed only the location would report a plausible point in Oklahoma as the best site. The defense in Python is to check the optimizer's success flag every time, and in either language to test the distance function on a known pair of cities, as the section on measuring distance recommended.

The second is not an error. Both scripts search with the Nelder-Mead method, which compares function values at a set of trial points, but the two implementations build the first set of points differently and stop by different rules. On the one-center problem, a single bowl, they differ only in the last printed decimal of the longitude. On the three-center problem, with its separate dips, the difference decides which dip a start falls into: Python's 40 starts reached the best answer 31 times and stopped in 6 places, while R's reached it 17 times and stopped in 12. The starting points differ too, because each language has its own random number generator, so the same seed does not give the same starts. The same is true of the random tours for 2-opt, which reached the shortest tour 14 times in 20 in Python and 13 in R. The best answers agree; the counts of how many starts reach them do not. A report of a multistart search should name the method and the number of starts along with the count.

The third difference is the most instructive. Given no starting values, R's nls warns that it is starting every parameter at 1 and then stops with an error. Python's curve_fit also starts every parameter at 1 when none are given, but it searches from there without complaint. For Tallow and Rye it returned a shape of 252.5 and an h of -11,472, a curve that jumps from $1,547 to $4,744 at the second call and stays flat after that. It reported no error. Fed into the plan, that curve says Tallow and Rye gains nothing beyond 2 calls, so the plan cuts its calls from 8 to 2 and spreads them elsewhere, and margin from calls falls by $2,545 a month. The chapter's Python code supplies starting values and bounds, which is why its estimates and its plan match R's.

The store choice model matches to three decimals, because both languages maximize the same smooth likelihood by the same method from the same start. A translation can still change the model without any change of defaults. Written with the attraction as size divided by exp(lambda times distance), instead of size divided by distance raised to the power lambda, the R code runs without complaint. Both forms appear in the literature, so the code looks reasonable, but they are different models: the exponential form lets a store's pull fall off at a constant rate per mile, which over-weights distant tracts relative to the power form here. Its decay of 0.255 per mile cannot be compared with 1.998, and its forecast for the new store is $33.25 million, 8 percent above the truth. The likelihood flags the mismatch, since the exponential model fits the trips worse (a log-likelihood of -39,146 against -37,393), but only an analyst who compares the two fits will see it.

The pattern is the book's lesson in miniature. The careful versions agree across languages. The careless ones fail differently: R stopped with an error on the broken distance and on the missing starting values, where Python returned plausible numbers, and neither language noticed the change of model. Each mistake was caught only by a check against something known: a distance between two cities, an optimizer's success flag, a fitted curve compared with the data it came from, the fit of one model against another.
