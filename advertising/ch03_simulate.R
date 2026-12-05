# Chapter 3: simulate the weekly sales and advertising data for Mossgrove Coffee
# (a fictional online coffee roaster). All numbers are invented for illustration.
# The true parameters are the values set below.
set.seed(3031)

n_weeks <- 156                       # three years of weekly data
week_start <- seq(as.Date("2023-01-02"), by = "week", length.out = n_weeks)
week_of_year <- as.integer(format(week_start, "%V"))

# Holiday gift season: the last six ISO weeks of the year
holiday <- as.integer(week_of_year >= 47)

# Advertising spending (dollars): a modest base, occasional bursts during the
# year, and heavy spending in the holiday season, when demand is also high.
spend <- round(runif(n_weeks, 15000, 25000))
burst_weeks <- which(holiday == 0 & runif(n_weeks) < 0.15)
spend[burst_weeks] <- spend[burst_weeks] + round(runif(length(burst_weeks), 30000, 60000))
spend[holiday == 1] <- round(runif(sum(holiday), 70000, 90000))

# True model
lambda_true <- 0.6     # weekly carryover rate
beta_true   <- 1.0     # dollars of sales per dollar of ad stock
lift_true   <- 90000   # extra weekly sales in the holiday season
base_true   <- 150000  # weekly sales with no ad stock outside the holidays

adstock <- numeric(n_weeks)
adstock[1] <- spend[1]
for (t in 2:n_weeks) adstock[t] <- spend[t] + lambda_true * adstock[t - 1]

sales <- round(base_true + beta_true * adstock + lift_true * holiday +
               rnorm(n_weeks, 0, 12000))

mossgrove <- data.frame(week = week_start, week_of_year = week_of_year,
                        holiday = holiday, spend = spend, sales = sales)
write.csv(mossgrove, "data/mossgrove_weekly.csv", row.names = FALSE)

# Media plan for Chapter 3's pricing section: one medium per day, Sep 1 to Dec 31
set.seed(3032)
days <- seq(as.Date("2025-09-01"), as.Date("2025-12-31"), by = "day")
medium <- sample(c("Social feed", "Short video", "Podcast"), length(days),
                 replace = TRUE, prob = c(0.45, 0.30, 0.25))
exposures <- sample(30:95, length(days), replace = TRUE)   # thousands
plan <- data.frame(date = days, medium = medium, exposures_k = exposures)
write.csv(plan, "data/media_plan.csv", row.names = FALSE)

# The same plan as it arrived from the media agency: a few rows were typed
# by hand with inconsistent spelling. Used for the planted error in Section 3.8.
plan_agency <- plan
sv <- which(plan_agency$medium == "Short video")
set.seed(3033)
typo_rows <- sort(sample(sv, 7))
plan_agency$medium[typo_rows] <- "Short Video"
write.csv(plan_agency, "data/media_plan_agency.csv", row.names = FALSE)

prices <- data.frame(medium = c("Social feed", "Short video", "Podcast"),
                     price_per_k = c(1.00, 2.00, 1.50))
write.csv(prices, "data/media_prices.csv", row.names = FALSE)

cat("Simulated", n_weeks, "weeks;", length(burst_weeks), "burst weeks;",
    length(typo_rows), "typo rows\n")
