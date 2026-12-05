# Chapter 16: the same analyses in R, with R's defaults ("Same Analysis in R").
# Run from this folder: Rscript translate_ch16.R
# Compare with python/ch16_main.py. Plain ASCII output.
suppressMessages(library(dplyr))

# Store promotion test: difference in store-level changes
st <- read.csv("data/store_promotion.csv")
st$change <- st$units_during - st$units_before
tw <- t.test(st$change[st$promo == 1], st$change[st$promo == 0])
ts <- t.test(st$change[st$promo == 1], st$change[st$promo == 0], var.equal = TRUE)
cat(sprintf("Store lift: %.2f\n", mean(st$change[st$promo == 1]) - mean(st$change[st$promo == 0])))
cat(sprintf("R default (Welch): t = %.3f, df = %.1f, p = %.2e, 95%% CI %.2f to %.2f\n",
            tw$statistic, tw$parameter, tw$p.value, tw$conf.int[1], tw$conf.int[2]))
cat(sprintf("var.equal = TRUE:  t = %.3f, df = %.0f, p = %.2e, 95%% CI %.2f to %.2f\n",
            ts$statistic, ts$parameter, ts$p.value, ts$conf.int[1], ts$conf.int[2]))

# Power: required visitors per group for 3.2% -> 3.52%
cat(sprintf("Per group for 3.2%% -> 3.52%%: %.0f visitors\n",
            power.prop.test(p1 = 0.032, p2 = 0.0352, power = 0.80)$n))

# Coupon test: two-proportion test
cp <- read.csv("data/coupon_test.csv")
ov <- cp %>% group_by(coupon) %>% summarise(customers = n(), buyers = sum(bought))
po <- prop.test(ov$buyers[2:1], ov$customers[2:1])
pn <- prop.test(ov$buyers[2:1], ov$customers[2:1], correct = FALSE)
cat(sprintf("Coupon: p = %.2e, 95%% CI %.2f to %.2f points; without correction p = %.2e, CI %.2f to %.2f\n",
            po$p.value, 100 * po$conf.int[1], 100 * po$conf.int[2],
            pn$p.value, 100 * pn$conf.int[1], 100 * pn$conf.int[2]))

# Checkout test on day 6 and day 28
ck <- read.csv("data/checkout_test.csv")
for (d in c(6, 28)) {
  x <- c(sum(ck$orders_b[1:d]), sum(ck$orders_a[1:d]))
  n <- c(sum(ck$visitors_b[1:d]), sum(ck$visitors_a[1:d]))
  cat(sprintf("Checkout day %d: p = %.4f; without correction p = %.4f\n", d,
              prop.test(x, n)$p.value, prop.test(x, n, correct = FALSE)$p.value))
}

# Sample ratio check on the product page test
pp <- read.csv("data/product_page_test.csv")
cat(sprintf("Sample ratio check: p = %.2e\n", chisq.test(table(pp$group), p = c(0.5, 0.5))$p.value))

# Do the coupon's effects differ across the 20 cells? (logistic regression)
cp$cell <- paste(cp$region, cp$age_group)
m0 <- glm(bought ~ coupon + cell, family = binomial, data = cp)
m1 <- glm(bought ~ coupon * cell, family = binomial, data = cp)
lr <- anova(m0, m1, test = "LRT")
cat(sprintf("Cells: LR chi-square = %.1f on %d df, p = %.3f\n",
            lr$Deviance[2], lr$Df[2], lr$`Pr(>Chi)`[2]))
