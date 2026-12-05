# Chapter 10: analyses shown in the text.
# Run from this folder: Rscript analysis_ch10.R
suppressMessages(library(dplyr))
options(width = 90)

hr <- function(title) cat("\n==== ", title, " ====\n", sep = "")

# ---------------------------------------------------------------
hr("A. Checkout test: daily looks")
ck <- read.csv("data/checkout_test.csv")
ck <- ck %>% mutate(cum_va = cumsum(visitors_a), cum_oa = cumsum(orders_a),
                    cum_vb = cumsum(visitors_b), cum_ob = cumsum(orders_b))
ck$rate_a <- ck$cum_oa / ck$cum_va
ck$rate_b <- ck$cum_ob / ck$cum_vb
ck$p_value <- sapply(seq_len(nrow(ck)), function(t)
  prop.test(c(ck$cum_ob[t], ck$cum_oa[t]), c(ck$cum_vb[t], ck$cum_va[t]))$p.value)
print(ck %>% transmute(day, old_rate = round(100 * rate_a, 2),
                       new_rate = round(100 * rate_b, 2),
                       p_value = round(p_value, 3)) %>% filter(day %in% c(1:8, 14, 21, 28)),
      row.names = FALSE)
first <- which(ck$p_value < 0.05)[1]
cat("First day with p < 0.05:", first, "\n")

# ---------------------------------------------------------------
hr("B. Peeking: 2,000 A/A tests with no true effect")
set.seed(2010)
n_sim <- 2000
days <- 28
look_p <- matrix(NA, n_sim, days)
for (i in 1:n_sim) {
  na <- rpois(days, 4000); nb <- rpois(days, 4000)
  ya <- rbinom(days, na, 0.032); yb <- rbinom(days, nb, 0.032)
  ca <- cumsum(ya); cb <- cumsum(yb); va <- cumsum(na); vb <- cumsum(nb)
  # two-proportion z-test without continuity correction (fast, vectorized)
  pa <- ca / va; pb <- cb / vb; pp <- (ca + cb) / (va + vb)
  z <- (pb - pa) / sqrt(pp * (1 - pp) * (1 / va + 1 / vb))
  look_p[i, ] <- 2 * pnorm(-abs(z))
}
fixed_end <- mean(look_p[, days] < 0.05)
daily_peek <- mean(apply(look_p, 1, function(p) any(p < 0.05)))
weekly_peek <- mean(apply(look_p[, c(7, 14, 21, 28)], 1, function(p) any(p < 0.05)))
first_cross <- apply(look_p, 1, function(p) which(p < 0.05)[1])
cat(sprintf("Declared a winner, one look at day 28:      %.1f%%\n", 100 * fixed_end))
cat(sprintf("Declared a winner, weekly looks (4):        %.1f%%\n", 100 * weekly_peek))
cat(sprintf("Declared a winner, daily looks (28):        %.1f%%\n", 100 * daily_peek))
cat(sprintf("Of daily-look false winners, share found by day 7: %.1f%%\n",
            100 * mean(first_cross[!is.na(first_cross)] <= 7)))
# Pocock-style constant threshold for 28 looks, found by simulation
thr <- quantile(apply(look_p, 1, min), 0.05)
cat(sprintf("Per-look threshold that keeps daily peeking at 5%%: %.4f\n", thr))
saveRDS(list(look_p = look_p), "data/peeking_sim.rds")

# ---------------------------------------------------------------
hr("C. Sample size and power")
pw <- power.prop.test(p1 = 0.032, p2 = 0.0352, power = 0.80)
cat(sprintf("Per group for 3.2%% -> 3.52%%: %.0f visitors\n", pw$n))
pw5 <- power.prop.test(p1 = 0.032, p2 = 0.0336, power = 0.80)
cat(sprintf("Per group for 3.2%% -> 3.36%%: %.0f visitors\n", pw5$n))
cat(sprintf("Days at 4,000 per group per day: %.1f and %.1f\n", pw$n / 4000, pw5$n / 4000))
set.seed(2011)
sim_power <- function(n, p1, p2, reps = 2000) {
  mean(replicate(reps, {
    y1 <- rbinom(1, n, p1); y2 <- rbinom(1, n, p2)
    prop.test(c(y2, y1), c(n, n))$p.value < 0.05
  }))
}
n80 <- ceiling(pw$n)
cat(sprintf("Simulated power at n = %d: %.3f\n", n80, sim_power(n80, 0.032, 0.0352)))
cat(sprintf("Simulated power at n = %d: %.3f\n", round(n80 / 2), sim_power(round(n80 / 2), 0.032, 0.0352)))
cat(sprintf("Simulated false positive rate at n = %d, no effect: %.3f\n", n80,
            sim_power(n80, 0.032, 0.032)))

# ---------------------------------------------------------------
hr("D. Product page test: the naive analysis")
pp <- read.csv("data/product_page_test.csv")
tab <- pp %>% group_by(group) %>% summarise(visitors = n(), orders = sum(converted),
                                            rate = round(100 * mean(converted), 3))
print(as.data.frame(tab), row.names = FALSE)
pt <- prop.test(tab$orders[2:1], tab$visitors[2:1])
cat(sprintf("Lift %.3f points, p = %.4f, 95%% CI %.3f to %.3f points\n",
            100 * (tab$rate[2] - tab$rate[1]) / 100, pt$p.value,
            100 * pt$conf.int[1], 100 * pt$conf.int[2]))

hr("D2. Sample ratio check")
srm <- chisq.test(tab$visitors, p = c(0.5, 0.5))
cat(sprintf("Visitors %d vs %d; share in new page %.4f; chi-square p = %.2e\n",
            tab$visitors[1], tab$visitors[2], tab$visitors[2] / sum(tab$visitors), srm$p.value))

hr("D3. Balance check")
bal <- pp %>% group_by(group) %>% summarise(old_app_share = round(mean(old_app), 4),
                                            mean_prior_orders = round(mean(prior_orders), 3))
print(as.data.frame(bal), row.names = FALSE)

hr("D4. Analysis restricted to new-app visitors")
pn <- pp %>% filter(old_app == 0)
tabn <- pn %>% group_by(group) %>% summarise(visitors = n(), orders = sum(converted),
                                             rate = round(100 * mean(converted), 3))
print(as.data.frame(tabn), row.names = FALSE)
cat(sprintf("Ratio check among new-app visitors: p = %.3f\n",
            chisq.test(tabn$visitors, p = c(0.5, 0.5))$p.value))
ptn <- prop.test(tabn$orders[2:1], tabn$visitors[2:1])
cat(sprintf("Lift %.3f points, p = %.3f, 95%% CI %.3f to %.3f points\n",
            tabn$rate[2] - tabn$rate[1], ptn$p.value,
            100 * ptn$conf.int[1], 100 * ptn$conf.int[2]))

# ---------------------------------------------------------------
hr("E. Store promotion test")
st <- read.csv("data/store_promotion.csv")
st$change <- st$units_during - st$units_before
grp <- st %>% group_by(promo) %>% summarise(stores = n(), before = round(mean(units_before), 1),
                                            during = round(mean(units_during), 1),
                                            sd_change = round(sd(change), 2),
                                            mean_change = round(mean(change), 2))
print(as.data.frame(grp), row.names = FALSE)
before_after <- mean(st$change[st$promo == 1])
during_only <- mean(st$units_during[st$promo == 1]) - mean(st$units_during[st$promo == 0])
did <- mean(st$change[st$promo == 1]) - mean(st$change[st$promo == 0])
cat(sprintf("Before-after, test stores only: %.2f\nDuring period, test minus control: %.2f\nDifference in differences: %.2f\n",
            before_after, during_only, did))
tw <- t.test(st$change[st$promo == 1], st$change[st$promo == 0])
cat(sprintf("Welch t-test (R default): t = %.3f, df = %.1f, p = %.2e, 95%% CI %.2f to %.2f\n",
            tw$statistic, tw$parameter, tw$p.value, tw$conf.int[1], tw$conf.int[2]))
ts <- t.test(st$change[st$promo == 1], st$change[st$promo == 0], var.equal = TRUE)
cat(sprintf("Equal-variance t-test:    t = %.3f, df = %.0f, p = %.2e, 95%% CI %.2f to %.2f\n",
            ts$statistic, ts$parameter, ts$p.value, ts$conf.int[1], ts$conf.int[2]))
margin <- 2.10; promo_days <- 28; cost <- 900
roi <- function(l) (l * margin * promo_days - cost) / cost
cat(sprintf("Return at estimate %.2f: %.1f%%; at low end %.2f: %.1f%%; at high end %.2f: %.1f%%\n",
            did, 100 * roi(did), tw$conf.int[1], 100 * roi(tw$conf.int[1]),
            tw$conf.int[2], 100 * roi(tw$conf.int[2])))
cat(sprintf("Break-even lift: %.2f units a day\n", cost / (margin * promo_days)))
cat(sprintf("True average lift in test stores: 18.00 units a day\n"))

# ---------------------------------------------------------------
hr("F. Coupon test: overall")
cp <- read.csv("data/coupon_test.csv")
ov <- cp %>% group_by(coupon) %>% summarise(customers = n(), buyers = sum(bought),
                                            rate = round(100 * mean(bought), 2))
print(as.data.frame(ov), row.names = FALSE)
po <- prop.test(ov$buyers[2:1], ov$customers[2:1])
cat(sprintf("Lift %.2f points, p = %.4f, 95%% CI %.2f to %.2f points (true expected lift 1.50)\n",
            ov$rate[2] - ov$rate[1], po$p.value, 100 * po$conf.int[1], 100 * po$conf.int[2]))

hr("F2. Searching 20 region-by-age cells")
cells <- cp %>% group_by(region, age_group) %>% group_modify(function(d, k) {
  a <- d %>% group_by(coupon) %>% summarise(n = n(), y = sum(bought), .groups = "drop")
  t <- suppressWarnings(prop.test(a$y[2:1], a$n[2:1]))
  data.frame(customers = sum(a$n),
             lift = round(100 * (a$y[2] / a$n[2] - a$y[1] / a$n[1]), 2),
             p_value = round(t$p.value, 4))
}) %>% ungroup() %>% arrange(p_value)
print(as.data.frame(head(cells, 5)), row.names = FALSE)
cat(sprintf("Cells with p < 0.05: %d of %d\n", sum(cells$p_value < 0.05), nrow(cells)))
cat(sprintf("Bonferroni threshold for 20 tests: %.4f\n", 0.05 / 20))
cat(sprintf("Chance of at least one p < 0.05 among 20 independent null tests: %.1f%%\n",
            100 * (1 - 0.95^20)))
cat("True lift in every cell: 0.30 x 5.0 = about 1.5 points, varying only with the cell's lapsed share\n")
top <- cells[1, ]
tc <- cp %>% filter(region == top$region, age_group == top$age_group)
cat(sprintf("Lapsed share in top cell: %.3f (overall %.3f)\n", mean(tc$lapsed), mean(cp$lapsed)))

hr("F3. The prespecified split: lapsed versus active")
sp <- cp %>% group_by(lapsed) %>% group_modify(function(d, k) {
  a <- d %>% group_by(coupon) %>% summarise(n = n(), y = sum(bought), .groups = "drop")
  t <- prop.test(a$y[2:1], a$n[2:1])
  data.frame(customers = sum(a$n),
             rate_no_coupon = round(100 * a$y[1] / a$n[1], 2),
             rate_coupon = round(100 * a$y[2] / a$n[2], 2),
             lift = round(100 * (a$y[2] / a$n[2] - a$y[1] / a$n[1]), 2),
             ci_low = round(100 * t$conf.int[1], 2), ci_high = round(100 * t$conf.int[2], 2),
             p_value = signif(t$p.value, 3))
}) %>% ungroup()
print(as.data.frame(sp), row.names = FALSE)
# interaction test: difference of the two lifts
a <- cp %>% group_by(lapsed, coupon) %>% summarise(n = n(), r = mean(bought), .groups = "drop")
se_l <- function(l) { s <- a[a$lapsed == l, ]; sqrt(sum(s$r * (1 - s$r) / s$n)) }
d_l <- function(l) { s <- a[a$lapsed == l, ]; s$r[s$coupon == 1] - s$r[s$coupon == 0] }
zint <- (d_l(1) - d_l(0)) / sqrt(se_l(1)^2 + se_l(0)^2)
cat(sprintf("Difference in lifts (lapsed minus active): %.2f points, z = %.2f, p = %.4f\n",
            100 * (d_l(1) - d_l(0)), zint, 2 * pnorm(-abs(zint))))

hr("F4. Does the coupon pay?")
# margin 40% of order value; the $8 coupon is used on every coupon-group purchase
prof <- cp %>% group_by(lapsed, coupon) %>%
  summarise(n = n(), margin_per_customer = mean(0.40 * order_value - 8 * coupon * bought),
            .groups = "drop")
pay <- prof %>% group_by(lapsed) %>%
  summarise(gain_per_1000_mailed = round(1000 * (margin_per_customer[coupon == 1] -
                                                   margin_per_customer[coupon == 0]), 0))
all_gain <- cp %>% group_by(coupon) %>%
  summarise(m = mean(0.40 * order_value - 8 * coupon * bought))
cat(sprintf("Everyone: %.0f dollars per 1,000 customers\n", 1000 * diff(all_gain$m)))
print(as.data.frame(pay), row.names = FALSE)
# truth: expected value per 1,000 under the simulation
aov_mean <- 64
tr_lapsed <- 1000 * (0.05 * 0.40 * aov_mean - 8 * (0.06 + 0.05))
tr_active <- 1000 * (0 - 8 * 0.22)
tr_all <- 0.3 * tr_lapsed + 0.7 * tr_active
cat(sprintf("True expected gain per 1,000: everyone %.0f, lapsed %.0f, active %.0f\n",
            tr_all, tr_lapsed, tr_active))

hr("F5. Do the cells really differ? Heterogeneity tests")
cp$cell <- interaction(cp$region, cp$age_group)
m0 <- glm(bought ~ coupon + cell, family = binomial, data = cp)
m1 <- glm(bought ~ coupon * cell, family = binomial, data = cp)
lr_cells <- anova(m0, m1, test = "LRT")
cat(sprintf("Coupon effect differs across the 20 cells? LR chi-square = %.1f on %d df, p = %.3f\n",
            lr_cells$Deviance[2], lr_cells$Df[2], lr_cells$`Pr(>Chi)`[2]))
m2 <- glm(bought ~ coupon * lapsed, family = binomial, data = cp)
m2a <- glm(bought ~ coupon + lapsed, family = binomial, data = cp)
lr_l <- anova(m2a, m2, test = "LRT")
cat(sprintf("Coupon effect differs by lapsed status? LR chi-square = %.1f on %d df, p = %.2e\n",
            lr_l$Deviance[2], lr_l$Df[2], lr_l$`Pr(>Chi)`[2]))

hr("F6. Winner's curse: mailing only the 'winning' cells")
winners <- cells %>% filter(p_value < 0.05)
wc <- cp %>% semi_join(winners, by = c("region", "age_group"))
wg <- wc %>% group_by(coupon) %>% summarise(m = mean(0.40 * order_value - 8 * coupon * bought),
                                            r = mean(bought))
cat(sprintf("Winning cells: %d cells, %d customers, observed lift %.2f points, observed gain %.0f per 1,000\n",
            nrow(winners), nrow(wc), 100 * diff(wg$r), 1000 * diff(wg$m)))
cat(sprintf("True expected gain in those cells: about %.0f per 1,000 (same as everyone)\n",
            mean(wc$lapsed) * tr_lapsed + (1 - mean(wc$lapsed)) * tr_active))
