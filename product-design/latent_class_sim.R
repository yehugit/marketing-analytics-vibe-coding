# Two-segment latent class logit (EM) and market simulators. Run from this folder.
cbc <- read.csv("data/cbc_choices.csv")
cbc$price_usd <- as.numeric(gsub("[$,]", "", cbc$price))
Xf <- function(d) cbind(rivetta = (d$brand == "Rivetta") * 1, corwin = (d$brand == "Corwin") * 1,
                        range70 = (d$range == 70) * 1, range100 = (d$range == 100) * 1,
                        middrive = (d$motor == "Mid-drive") * 1, light = (d$weight == 50) * 1,
                        price100 = d$price_usd / 100)
X <- Xf(cbc); y <- cbc$chosen
task <- paste(cbc$resp, cbc$task)
prob_rows <- function(b) {            # choice probability of every row
  v <- as.vector(X %*% b); ev <- exp(v - ave(v, task, FUN = max)); ev / ave(ev, task, FUN = sum)
}
neg_ll_w <- function(b, w) { p <- prob_rows(b); -sum(w[y == 1] * log(p[y == 1])) }

# ---- EM for two latent classes ----
set.seed(2)
K <- 2; resp <- cbc$resp; R <- max(resp)
pooled <- optim(rep(0, ncol(X)), neg_ll_w, w = rep(1, nrow(X)), method = "BFGS")$par
B <- rbind(pooled * c(1, 1, 1.4, 1.4, 0.7, 1.4, 0.6), pooled * c(1, 1, 0.6, 0.6, 1.4, 0.6, 1.6))
pi_k <- c(0.5, 0.5)
for (it in 1:60) {
  # E-step: likelihood of each respondent's 12 choices under each class
  L <- sapply(1:K, function(k) { p <- prob_rows(B[k, ]); tapply(log(p[y == 1]), resp[y == 1], sum) })
  L <- sweep(L, 2, log(pi_k), "+")
  post <- exp(L - apply(L, 1, max)); post <- post / rowSums(post)
  pi_k <- colMeans(post)
  # M-step: weighted logit for each class
  for (k in 1:K) B[k, ] <- optim(B[k, ], neg_ll_w, w = post[resp, k], method = "BFGS")$par
}
colnames(B) <- colnames(X)
ord <- order(B[, "range100"], decreasing = TRUE)        # label the range-loving class first
B <- B[ord, ]; pi_k <- pi_k[ord]; post <- post[, ord]
lc <- data.frame(class = c("Class 1", "Class 2"), share = round(pi_k, 3), round(B, 3))
print(lc)
truth <- read.csv("data/true_partworths.csv"); print(truth)
ind <- read.csv("data/true_individual.csv")
cat("Share of true Commuters assigned to Class 1:",
    round(mean(post[ind$segment == "Commuters", 1] > 0.5), 3),
    " Share of true Weekenders assigned to Class 2:",
    round(mean(post[ind$segment == "Weekenders", 2] > 0.5), 3), "\n")
wtp <- function(b) -b["range100"] / b["price100"] * 100
cat(sprintf("WTP for 100 vs 40 miles: Class 1 $%.0f, Class 2 $%.0f\n", wtp(B[1, ]), wtp(B[2, ])))
ind_wtp <- -ind$range100 / ind$price100 * 100
cat(sprintf("True mean of individual WTP $%.0f; median $%.0f\n", mean(ind_wtp), median(ind_wtp)))
saveRDS(list(B = B, pi = pi_k, pooled = pooled), "data/latent_class_fit.rds")

# ---- Market simulator ----
prod <- function(name, brand, range, motor, weight, price)
  data.frame(name, brand, range, motor, weight, price_usd = price)
base <- rbind(prod("Halverton Commute 70", "Halverton", 70, "Mid-drive", 62, 1500),
              prod("Rivetta Range 100",    "Rivetta",  100, "Hub",       50, 2400),
              prod("Corwin Basic",         "Corwin",    40, "Hub",       62,  900))
shares <- function(mk, b) { v <- as.vector(Xf(mk) %*% b); exp(v) / sum(exp(v)) }
sim_all <- function(mk) {
  Xm <- Xf(mk)
  pooled_s <- shares(mk, pooled)
  lc_s <- pi_k[1] * shares(mk, B[1, ]) + pi_k[2] * shares(mk, B[2, ])
  Bi <- as.matrix(ind[, colnames(Xm)])
  V <- Bi %*% t(Xm); P <- exp(V) / rowSums(exp(V))
  data.frame(product = mk$name, pooled = round(100 * pooled_s, 1),
             latent_class = round(100 * lc_s, 1), true = round(100 * colMeans(P), 1))
}
cat("\nBase market\n"); s0 <- sim_all(base); print(s0)
dup <- rbind(base, prod("Halverton Commute 70 Sport", "Halverton", 70, "Mid-drive", 62, 1500))
cat("\nAdd an identical second model (only the color differs)\n"); s1 <- sim_all(dup); print(s1[, c("product", "pooled", "latent_class")])
new <- rbind(base, prod("Halverton Commute 100", "Halverton", 100, "Mid-drive", 50, 2400))
cat("\nAdd a premium long-range model\n"); s2 <- sim_all(new); print(s2)
src <- function(a, b) round(a[1:3] - b[1:3], 1)
cat("\nWhere the premium model's share comes from (points lost by each existing product)\n")
print(data.frame(product = base$name, pooled = src(s0$pooled, s2$pooled),
                 latent_class = src(s0$latent_class, s2$latent_class), true = src(s0$true, s2$true)))
saveRDS(list(s0 = s0, s1 = s1, s2 = s2), "data/simulator_results.rds")
