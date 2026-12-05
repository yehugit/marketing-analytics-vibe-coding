# Chapter 6 additions: survey answers and product purchases for Ferncastle Outfitters
# (fictional, simulated). Writes data/ferncastle_survey.csv, data/ferncastle_survey_truth.csv,
# data/ferncastle_products.csv, data/ferncastle_purchases.csv. Plain ASCII only.
set.seed(6062)
dir.create("data", showWarnings = FALSE)

# ---------------------------------------------------------------
# 1. Attitude survey: 8 yes/no items, 3 latent classes
# ---------------------------------------------------------------
n <- 1500
class_names <- c("Performance seekers", "Value hunters", "Casual browsers")
class_prob  <- c(0.50, 0.30, 0.20)
cls <- sample(1:3, n, replace = TRUE, prob = class_prob)
items <- c("brand_matters", "reads_reviews", "waits_for_sale", "buys_premium",
           "outdoors_weekly", "compares_prices", "shops_in_store", "likes_new_gear")
# probability of answering yes, by class (rows) and item (columns)
P <- rbind(
  c(0.80, 0.70, 0.30, 0.80, 0.75, 0.35, 0.40, 0.80),
  c(0.25, 0.80, 0.85, 0.15, 0.50, 0.85, 0.40, 0.35),
  c(0.40, 0.20, 0.45, 0.30, 0.20, 0.30, 0.75, 0.30))
colnames(P) <- items
Y <- t(sapply(cls, function(k) as.integer(runif(length(items)) < P[k, ])))
colnames(Y) <- items
survey <- data.frame(respondent_id = sprintf("R%04d", 1:n), Y)
write.csv(survey, "data/ferncastle_survey.csv", row.names = FALSE)
write.csv(data.frame(respondent_id = survey$respondent_id, true_class = class_names[cls]),
          "data/ferncastle_survey_truth.csv", row.names = FALSE)

# ---------------------------------------------------------------
# 2. A year of purchases for the 2,000 customers of the main file
# ---------------------------------------------------------------
truth <- read.csv("data/ferncastle_true_segments.csv")
segs <- c("Trail runner", "Family camper", "Gear enthusiast", "Gift buyer")
cats <- c("Running", "Camping", "Technical", "Gifts", "Apparel", "Basics")
products <- data.frame(
  product_id = sprintf("P%02d", 1:60),
  category = rep(cats, each = 10))
names_by_cat <- list(
  Running   = c("Trail shoe", "Road shoe", "Running vest", "Trail sock pack", "Gaiters",
                "Hydration flask", "Running cap", "Shoe insoles", "Race belt", "Arm sleeves"),
  Camping   = c("Family tent", "Sleeping bag", "Camp stove", "Camp chair", "Cooler",
                "Lantern", "Air mattress", "Camp kitchen set", "Tarp", "Kids sleeping bag"),
  Technical = c("Climbing harness", "Belay device", "Ice axe", "GPS watch", "Trekking poles",
                "Bivy sack", "Water filter", "Avalanche beacon", "Carabiner set", "Ultralight pack"),
  Gifts     = c("Gift card", "Mug", "Holiday ornament", "Blanket", "Picture book",
                "Puzzle", "Candle", "Flask gift set", "Calendar", "Keychain"),
  Apparel   = c("Rain jacket", "Fleece", "Base layer", "Hiking pants", "Down vest",
                "Sun hoodie", "Beanie", "Gloves", "Shorts", "Wind shell"),
  Basics    = c("Hiking socks", "Water bottle", "Headlamp", "Sunscreen", "Lip balm",
                "Bandana", "First aid kit", "Hand warmers", "Batteries", "Bug spray"))
products$product_name <- unlist(names_by_cat[cats])
# popularity: the Basics are best sellers for everyone; other products vary
pop <- exp(rnorm(60, 0, 0.5))
pop[products$category == "Basics"] <- pop[products$category == "Basics"] * 6
# affinity of each true segment for each category (rows segments, columns categories)
A <- rbind(
  "Trail runner"    = c(Running = 3.0, Camping = 0.3, Technical = 0.6, Gifts = 0.3, Apparel = 1.0, Basics = 1),
  "Family camper"   = c(0.3, 3.0, 0.4, 0.5, 1.0, 1),
  "Gear enthusiast" = c(0.6, 0.8, 3.0, 0.3, 1.0, 1),
  "Gift buyer"      = c(0.3, 0.3, 0.2, 3.0, 1.0, 1))
activity <- exp(rnorm(nrow(truth), 0, 0.4))
cat_idx <- match(products$category, cats)
rate <- outer(activity, pop) * A[truth$true_segment, cat_idx] * 0.20
counts <- matrix(rpois(length(rate), rate), nrow = nrow(rate))
long <- which(counts > 0, arr.ind = TRUE)
purchases <- data.frame(customer_id = truth$customer_id[long[, 1]],
                        product_id = products$product_id[long[, 2]],
                        units = counts[long])
purchases <- purchases[order(purchases$customer_id, purchases$product_id), ]
write.csv(products, "data/ferncastle_products.csv", row.names = FALSE)
write.csv(purchases, "data/ferncastle_purchases.csv", row.names = FALSE)
cat("Survey rows:", nrow(survey), " Purchase rows:", nrow(purchases),
    " Units:", sum(purchases$units), "\n")
cat("True class shares:", round(table(cls) / n, 3), "\n")
