# Chapter 7 simulation: online reviews of the eight Fernhollow brands.
# Word choice depends on each brand's true position; every review also uses
# generic category words. Big brands get more reviews; some brands' fans write longer ones.
# Seed 7072. Writes data/reviews.csv (one row per review). Plain ASCII only.
set.seed(7072)
truth  <- read.csv("data/true_positions.csv")
brands <- truth$brand
n_rev  <- c(Larkspring = 420, Tidewick = 330, Fennoway = 60, Halcyra = 170,
            Marrowbay = 130, Coralith = 60, Silvane = 110, Quenby = 40)[brands]
mean_len <- c(Larkspring = 18, Tidewick = 18, Fennoway = 45, Halcyra = 20,
              Marrowbay = 22, Coralith = 45, Silvane = 20, Quenby = 40)[brands]

generic <- c("sparkling", "water", "bubbles", "can", "drink", "taste",
             "flavor", "bought", "fridge", "summer", "store", "pack")
attr_words <- data.frame(
  word = c("natural", "clean", "light", "healthy", "pure", "crisp",
           "sweet", "sugary", "candy", "syrupy", "bold", "fun",
           "elegant", "classy", "luxury", "pricey", "gift", "refined",
           "cheap", "bargain", "value", "deal", "basic", "budget"),
  w = c(rep(1, 6), rep(-1, 6), rep(0, 12)),
  p = c(rep(0, 12), rep(1, 6), rep(-1, 6)))
p_generic <- 0.65   # share of words in a review that are generic category words
beta <- 1.3         # how strongly a brand's position shapes its descriptive words

rows <- list(); k <- 0
for (b in seq_along(brands)) {
  z <- c(truth$wholesome[b], truth$premium[b])
  wt <- exp(beta * (attr_words$w * z[1] + attr_words$p * z[2]))
  for (r in seq_len(n_rev[b])) {
    L <- max(5, rpois(1, mean_len[b]))
    n_gen <- rbinom(1, L, p_generic)
    words <- c(sample(generic, n_gen, replace = TRUE),
               sample(attr_words$word, L - n_gen, replace = TRUE, prob = wt))
    k <- k + 1
    rows[[k]] <- data.frame(review_id = k, brand = brands[b],
                            text = paste(sample(words), collapse = " "))
  }
}
reviews <- do.call(rbind, rows)
write.csv(reviews, "data/reviews.csv", row.names = FALSE)
cat("reviews:", nrow(reviews), "\n")
