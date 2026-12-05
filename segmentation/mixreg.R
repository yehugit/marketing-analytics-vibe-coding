# Chapter 6: mixture regression in R (Same Analysis in R).
# Run from the chapter folder: Rscript mixreg.R   (flexmix 2.3.19, R 4.3.3)
library(flexmix)
set.seed(1)
test <- read.csv("data/ferncastle_discount_test.csv")
cust <- read.csv("data/ferncastle_customers.csv")
test <- merge(test, cust[, c("customer_id", "income_band", "has_kids", "age")], by = "customer_id")
test$age_10yr <- (test$age - 40) / 10
test$low_income <- test$income_band == "Low"
# "| customer_id" keeps each customer's 12 mailings in one segment;
# the concomitant model lets what is on file predict membership
fits <- stepFlexmix(spend ~ discount_pct | customer_id, data = test, k = 1:4, nrep = 5,
                    concomitant = FLXPmultinom(~ low_income + has_kids + age_10yr), verbose = FALSE)
print(round(BIC(fits)))
best <- getModel(fits, "3")
print(round(parameters(best), 2))
print(round(prior(best), 2))
truth <- read.csv("data/ferncastle_response_truth.csv")
seg <- tapply(clusters(best), test$customer_id, function(x) x[1])
print(table(truth$response_segment[match(names(seg), truth$customer_id)], seg))
print(round(parameters(best, which = "concomitant"), 2))
