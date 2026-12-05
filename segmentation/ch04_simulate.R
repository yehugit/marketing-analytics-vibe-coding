# Chapter 4 simulation: Ferncastle Outfitters (fictional)
# Creates three data files in segmentation/data/. Plain ASCII only.
set.seed(4041)
dir.create("data", showWarnings = FALSE)

# ---------------------------------------------------------------
# 1. Customer file with four true segments (for cluster analysis)
# ---------------------------------------------------------------
n <- 2000
seg_names <- c("Trail runner", "Family camper", "Gear enthusiast", "Gift buyer")
seg_prob  <- c(0.25, 0.30, 0.20, 0.25)
segment <- sample(seg_names, n, replace = TRUE, prob = seg_prob)

# segment-level means
orders_mean   <- c("Trail runner" = 9,  "Family camper" = 4,  "Gear enthusiast" = 6,  "Gift buyer" = 1.6)
aov_mean      <- c("Trail runner" = 65, "Family camper" = 140, "Gear enthusiast" = 210, "Gift buyer" = 95)
footwear_mean <- c("Trail runner" = 0.70, "Family camper" = 0.15, "Gear enthusiast" = 0.20, "Gift buyer" = 0.25)
camping_mean  <- c("Trail runner" = 0.10, "Family camper" = 0.65, "Gear enthusiast" = 0.35, "Gift buyer" = 0.15)
holiday_mean  <- c("Trail runner" = 0.15, "Family camper" = 0.15, "Gear enthusiast" = 0.20, "Gift buyer" = 0.80)
age_mean      <- c("Trail runner" = 33, "Family camper" = 41, "Gear enthusiast" = 45, "Gift buyer" = 50)

clip01 <- function(x) pmin(pmax(x, 0.01), 0.99)

orders <- pmax(1, rpois(n, orders_mean[segment]))
aov    <- aov_mean[segment] * exp(rnorm(n, 0, 0.45))
annual_spend <- round(orders * aov, 2)
share_footwear <- round(clip01(rnorm(n, footwear_mean[segment], 0.10)), 3)
share_camping  <- round(clip01(rnorm(n, camping_mean[segment], 0.10)), 3)
share_holiday  <- round(clip01(rnorm(n, holiday_mean[segment], 0.10)), 3)
age <- round(pmin(pmax(rnorm(n, age_mean[segment], 9), 18), 80))

# households with children and income band, for the row/column percentage example
kids_prob <- c("Trail runner" = 0.20, "Family camper" = 0.85, "Gear enthusiast" = 0.35, "Gift buyer" = 0.40)
has_kids <- ifelse(runif(n) < kids_prob[segment], "Yes", "No")
income_band <- ifelse(runif(n) < 0.5 + 0.1 * (segment == "Gear enthusiast"), "High", "Low")
# purchase of a family tent depends on children, not on income
p_tent <- ifelse(has_kids == "Yes", 0.55, 0.06)
bought_family_tent <- ifelse(runif(n) < p_tent, "Yes", "No")

customers <- data.frame(
  customer_id = sprintf("C%04d", 1:n),
  annual_spend, orders, share_footwear, share_camping, share_holiday, age,
  has_kids, income_band, bought_family_tent
)
write.csv(customers, "data/ferncastle_customers.csv", row.names = FALSE)
# true segments are saved in their own file; the chapter uses them to score the clusters
write.csv(data.frame(customer_id = customers$customer_id, true_segment = segment),
          "data/ferncastle_true_segments.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 2. Guided-trip bookings: averages that hide opposite patterns
# ---------------------------------------------------------------
m <- 1000
party <- sample(c("Solo", "Family"), m, replace = TRUE, prob = c(0.5, 0.5))
age_trip <- round(runif(m, 25, 65))
# solo travelers spend less as they age; family bookers spend more as they age
trip_spend <- ifelse(party == "Solo",
                     2600 - 25 * (age_trip - 25),
                     1600 + 25 * (age_trip - 25)) + rnorm(m, 0, 350)
trips <- data.frame(booking_id = sprintf("T%04d", 1:m), age = age_trip,
                    party = party, trip_spend = round(trip_spend, 2))
write.csv(trips, "data/ferncastle_trips.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 3. Monthly unit sales by product group, three years
# ---------------------------------------------------------------
months <- expand.grid(month = 1:12, year = 2023:2025)
groups <- c("Footwear", "Camping", "Gift cards")
monthly <- do.call(rbind, lapply(groups, function(g) {
  base <- switch(g, "Footwear" = 4000, "Camping" = 3000, "Gift cards" = 800)
  seas <- switch(g,
    "Footwear"   = 1 + 0.05 * sin(2 * pi * (months$month - 3) / 12),
    "Camping"    = 1 + 0.55 * sin(2 * pi * (months$month - 4) / 12),
    "Gift cards" = ifelse(months$month == 12, 4.5, ifelse(months$month == 11, 1.8, 0.7)))
  trend <- 1 + 0.04 * (months$year - 2023)
  data.frame(year = months$year, month = months$month, group = g,
             units = round(base * seas * trend * exp(rnorm(nrow(months), 0, 0.05))))
}))
write.csv(monthly, "data/ferncastle_monthly.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 4. A customer file with NO segments (for the limits box)
# ---------------------------------------------------------------
k <- 2000
noseg <- data.frame(
  annual_spend = round(exp(rnorm(k, log(550), 0.6)), 2),
  orders = rpois(k, 5) + 1,
  share_footwear = round(clip01(rnorm(k, 0.3, 0.12)), 3),
  share_camping = round(clip01(rnorm(k, 0.3, 0.12)), 3),
  share_holiday = round(clip01(rnorm(k, 0.3, 0.12)), 3),
  age = round(rnorm(k, 42, 11))
)
write.csv(noseg, "data/ferncastle_noseg.csv", row.names = FALSE)

cat("Wrote", nrow(customers), "customers,", nrow(trips), "trips,",
    nrow(monthly), "monthly rows,", nrow(noseg), "no-segment rows\n")
print(table(segment))
