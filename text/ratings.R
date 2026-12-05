# Chapter 18: who writes reviews? Ratings compared with all buyers.
suppressMessages(library(dplyr))
buyers  <- read.csv("data/buyers.csv")
reviews <- read.csv("data/reviews.csv")

cat("Buyers:", nrow(buyers), " Reviews:", nrow(reviews),
    " Review rate:", round(nrow(reviews) / nrow(buyers), 3), "\n\n")

cat("Satisfaction of all buyers versus star ratings in reviews (percent)\n")
tab <- rbind(all_buyers = round(100 * prop.table(table(factor(buyers$satisfaction, 1:5))), 1),
             reviews    = round(100 * prop.table(table(factor(reviews$stars, 1:5))), 1))
print(tab)

cat("\nAverage by product\n")
a <- buyers %>% group_by(product) %>% summarise(all_buyers = round(mean(satisfaction), 2))
b <- reviews %>% group_by(product) %>% summarise(review_stars = round(mean(stars), 2))
print(left_join(a, b, by = "product"))

cat("\nShare of buyers who are satisfied (4 or 5) versus share of reviews with 4 or 5 stars\n")
print(c(all_buyers = round(mean(buyers$satisfaction >= 4), 3),
        reviews = round(mean(reviews$stars >= 4), 3)))
cat("Share of buyers who are unhappy (1 or 2) versus share of reviews with 1 or 2 stars\n")
print(c(all_buyers = round(mean(buyers$satisfaction <= 2), 3),
        reviews = round(mean(reviews$stars <= 2), 3)))
