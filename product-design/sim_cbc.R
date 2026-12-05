# Simulate a choice-based conjoint study for Halverton Cycles (fictional e-bike maker).
# Run from this folder (the chapter folder): Rscript sim_cbc.R
# All data are invented. True part-worths for the worked example are written to
# data/true_partworths.csv and data/true_individual.csv (the chapter states them).
set.seed(10101)

n_resp  <- 500
n_task  <- 12
n_alt   <- 3

levels_list <- list(
  brand  = c("Halverton", "Rivetta", "Corwin"),
  range  = c(40, 70, 100),          # miles per charge
  motor  = c("Hub", "Mid-drive"),
  weight = c(62, 50),               # pounds
  price  = c(900, 1500, 2400)       # dollars (unequally spaced on purpose)
)

# True segment-level utilities (logit scale). Price is linear in dollars.
truth <- data.frame(
  segment   = c("Commuters", "Weekenders"),
  share     = c(0.6, 0.4),
  rivetta   = c(0.20, 0.30),
  corwin    = c(-0.10, 0.10),
  range70   = c(0.80, 0.40),
  range100  = c(1.30, 0.60),
  middrive  = c(0.50, 0.90),
  light     = c(0.60, 0.30),
  price100  = c(-0.10, -0.22)       # utility per $100
)
taste_sd <- 0.15                    # person-to-person spread around the segment means

seg <- sample(1:2, n_resp, replace = TRUE, prob = truth$share)
coef_names <- c("rivetta", "corwin", "range70", "range100", "middrive", "light", "price100")
B <- t(sapply(seg, function(s) {
  b <- unlist(truth[s, coef_names])
  b + rnorm(length(b), 0, taste_sd) * c(1, 1, 1, 1, 1, 1, 0.1)
}))
colnames(B) <- coef_names

make_profile <- function() {
  data.frame(brand  = sample(levels_list$brand, 1),
             range  = sample(levels_list$range, 1),
             motor  = sample(levels_list$motor, 1),
             weight = sample(levels_list$weight, 1),
             price  = sample(levels_list$price, 1))
}
xmat <- function(d) {
  cbind(rivetta  = as.numeric(d$brand == "Rivetta"),
        corwin   = as.numeric(d$brand == "Corwin"),
        range70  = as.numeric(d$range == 70),
        range100 = as.numeric(d$range == 100),
        middrive = as.numeric(d$motor == "Mid-drive"),
        light    = as.numeric(d$weight == 50),
        price100 = d$price / 100)
}

rows <- vector("list", n_resp * n_task)
k <- 0
for (i in 1:n_resp) for (t in 1:n_task) {
  repeat {
    d <- do.call(rbind, replicate(n_alt, make_profile(), simplify = FALSE))
    if (nrow(unique(d)) == n_alt) break
  }
  v <- as.vector(xmat(d) %*% B[i, ])
  p <- exp(v) / sum(exp(v))
  ch <- sample(1:n_alt, 1, prob = p)
  k <- k + 1
  d$price <- paste0("$", formatC(d$price, format = "d", big.mark = ","))   # exported as labels, as survey platforms do
  rows[[k]] <- data.frame(resp = i, task = t, alt = 1:n_alt, d, chosen = as.integer(1:n_alt == ch))
}
cbc <- do.call(rbind, rows)
write.csv(cbc, "data/cbc_choices.csv", row.names = FALSE)

# Population-average true part-worths (for comparison with a single pooled model)
avg <- colSums(truth[, coef_names] * truth$share)
tp <- rbind(truth[, c("segment", "share", coef_names)],
            data.frame(segment = "Population average", share = 1, t(avg)))
write.csv(tp, "data/true_partworths.csv", row.names = FALSE)
# Individual true coefficients and segments (used to compute true market shares)
write.csv(data.frame(resp = 1:n_resp, segment = truth$segment[seg], B), "data/true_individual.csv", row.names = FALSE)
cat("Rows:", nrow(cbc), " Respondents:", n_resp, " Commuters:", sum(seg == 1), "\n")
