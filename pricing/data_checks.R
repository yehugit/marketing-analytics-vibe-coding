# Chapter 12: two data checks that need no model.
# Run from inside the pricing folder: Rscript data_checks.R
pints <- read.csv("data/cobbleford_weekly.csv")

# 1. Four weeks that show why cost-driven price changes reveal demand and weather-driven ones do not
show <- pints[pints$week %in% c(52, 131, 31, 76), c("week", "date", "temp_f", "unit_cost", "price", "units")]
print(show[match(c(52, 131, 31, 76), show$week), ], row.names = FALSE)
pair_ratio <- function(w1, w2) {
  a <- pints[pints$week == w1, ]; b <- pints[pints$week == w2, ]
  round(log(b$units / a$units) / log(b$price / a$price), 2)
}
cat("Same cost, different weather (weeks 52 and 131): ratio", pair_ratio(52, 131), "\n")
cat("Same weather, different cost (weeks 31 and 76):   ratio", pair_ratio(31, 76), "\n")
cat("price change weeks 52->131:", round(100 * (pints$price[pints$week == 131] / pints$price[pints$week == 52] - 1)),
    "percent; units change:", round(100 * (pints$units[pints$week == 131] / pints$units[pints$week == 52] - 1)), "percent\n")

# 2. Harrowgate: a column stuck at a known ceiling is a censored measure
h <- read.csv("data/harrowgate_nights.csv")
cat("\nMaximum full_sold:", max(h$full_sold), " nights at the maximum:", sum(h$full_sold == max(h$full_sold)),
    " sold-out nights:", sum(h$sold_out), "\n")
cat("Mean full_sold on open nights:", round(mean(h$full_sold[!h$sold_out]), 1), "\n")
print(h[h$night %in% c(4, 9, 1, 2), ][c(3, 4, 1, 2), ], row.names = FALSE)
