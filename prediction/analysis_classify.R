# analysis_classify.R
# Chapter 5: predicting which Linden Hill members will buy baby products in the next 90 days.
# Run from inside the prediction folder.
suppressMessages({library(dplyr); library(rpart); library(ranger); library(gbm)
                  library(glmnet); library(pROC); library(ggplot2)})
members <- read.csv("data/members.csv")
X_names <- setdiff(names(members), c("member_id", "baby_next90", "split", "fold", "sample800"))
auc_of <- function(y, p) as.numeric(auc(roc(y, p, quiet = TRUE)))

set.seed(505)
test_rows <- sample(nrow(members), 6000)
train <- members[-test_rows, ]
test  <- members[test_rows, ]
cat("Train:", nrow(train), " Test:", nrow(test), " test event rate:", round(mean(test$baby_next90), 4), "\n")

## 1. The 95 percent accuracy trap
cat("\n-- Accuracy of predicting 'no' for everyone:", round(mean(test$baby_next90 == 0), 4), "\n")

## 2. Logistic regression with every feature
fml <- as.formula(paste("baby_next90 ~", paste(X_names, collapse = " + ")))
logit <- glm(fml, data = train, family = binomial)
p_logit <- predict(logit, test, type = "response")
pred05 <- as.integer(p_logit >= 0.5)
cm <- table(predicted = pred05, actual = test$baby_next90)
cat("\n-- Logistic, threshold 0.5\n"); print(cm)
tp <- sum(pred05 == 1 & test$baby_next90 == 1); fp <- sum(pred05 == 1 & test$baby_next90 == 0)
fn <- sum(pred05 == 0 & test$baby_next90 == 1)
cat(sprintf("accuracy %.4f  precision %.3f  recall %.3f  AUC %.3f\n",
            mean(pred05 == test$baby_next90), tp / (tp + fp), tp / (tp + fn),
            auc_of(test$baby_next90, p_logit)))

## 3. Trees: grown out versus pruned
deep <- rpart(fml, data = train, method = "class",
              control = rpart.control(cp = 0, minsplit = 10, xval = 10))
p_deep_tr <- predict(deep, train)[, 2]; p_deep_te <- predict(deep, test)[, 2]
best_cp <- deep$cptable[which.min(deep$cptable[, "xerror"]), "CP"]
pruned <- prune(deep, cp = best_cp)
p_pr_tr <- predict(pruned, train)[, 2]; p_pr_te <- predict(pruned, test)[, 2]
cat("\n-- Trees\n")
cat(sprintf("deep tree:   %d leaves, train AUC %.3f, test AUC %.3f\n",
            sum(deep$frame$var == "<leaf>"), auc_of(train$baby_next90, p_deep_tr), auc_of(test$baby_next90, p_deep_te)))
cat(sprintf("pruned tree: %d leaves, train AUC %.3f, test AUC %.3f\n",
            sum(pruned$frame$var == "<leaf>"), auc_of(train$baby_next90, p_pr_tr), auc_of(test$baby_next90, p_pr_te)))

# Depth curve for Figure 5.4: depth is chosen by five-fold cross-validation inside the
# training set; the test set is used once, for the chosen depth.
set.seed(51)
fold <- sample(rep(1:5, length.out = nrow(train)))
cv_auc <- function(ctrl) {
  p <- numeric(nrow(train))
  for (k in 1:5) {
    f <- rpart(fml, data = train[fold != k, ], method = "class", control = ctrl)
    p[fold == k] <- predict(f, train[fold == k, ])[, 2]
  }
  auc_of(train$baby_next90, p)
}
grow <- function(depth) rpart.control(cp = 0, maxdepth = depth, minsplit = 10, xval = 0)
cat(sprintf("deep tree cross-validated AUC %.3f\n", cv_auc(grow(30))))
depth_curve <- do.call(rbind, lapply(1:12, function(d) {
  f <- rpart(fml, data = train, method = "class", control = grow(d))
  data.frame(depth = d, train = auc_of(train$baby_next90, predict(f, train)[, 2]),
             cv = cv_auc(grow(d)))
}))
print(round(depth_curve, 3))
best_depth <- depth_curve$depth[which.max(depth_curve$cv)]
final_tree <- rpart(fml, data = train, method = "class", control = grow(best_depth))
cat(sprintf("chosen depth %d: test AUC %.3f\n", best_depth,
            auc_of(test$baby_next90, predict(final_tree, test)[, 2])))
png("figures/fig5_1_depth.png", width = 1600, height = 1000, res = 220)
print(ggplot(tidyr::pivot_longer(depth_curve, -depth, names_to = "data", values_to = "auc") %>%
               mutate(data = recode(data, train = "Training data", cv = "Cross-validation")),
             aes(depth, auc, linetype = data)) + geom_line() + geom_point() +
        geom_vline(xintercept = best_depth, colour = "grey60") +
        annotate("text", x = best_depth + 0.2, y = 0.56, hjust = 0, size = 3,
                 label = paste("depth chosen by cross-validation:", best_depth)) +
        scale_x_continuous(breaks = 1:12) +
        labs(x = "Maximum tree depth", y = "Area under the curve", linetype = NULL) + theme_minimal())
invisible(dev.off())

## 4. Random forest and gradient boosting
rf <- ranger(fml, data = transform(train, baby_next90 = factor(baby_next90)),
             probability = TRUE, num.trees = 500, importance = "permutation", seed = 5)
p_rf <- predict(rf, test)$predictions[, "1"]
set.seed(55)
gb <- gbm(fml, data = train, distribution = "bernoulli", n.trees = 1500,
          interaction.depth = 3, shrinkage = 0.02, cv.folds = 5, verbose = FALSE)
best_iter <- gbm.perf(gb, method = "cv", plot.it = FALSE)
p_gb <- predict(gb, test, n.trees = best_iter, type = "response")
cat("\n-- Ensembles\n")
cat(sprintf("random forest test AUC %.3f\n", auc_of(test$baby_next90, p_rf)))
cat(sprintf("boosting (%d trees) test AUC %.3f\n", best_iter, auc_of(test$baby_next90, p_gb)))

## 5. Regularization: full training data, then a small sample
xm <- model.matrix(fml, train)[, -1]; xt <- model.matrix(fml, test)[, -1]
set.seed(5)
cv_lasso <- cv.glmnet(xm, train$baby_next90, family = "binomial", alpha = 1)
cv_ridge <- cv.glmnet(xm, train$baby_next90, family = "binomial", alpha = 0)
p_lasso <- as.numeric(predict(cv_lasso, xt, s = "lambda.1se", type = "response"))
lasso_kept <- rownames(coef(cv_lasso, s = "lambda.1se"))[as.numeric(coef(cv_lasso, s = "lambda.1se")) != 0][-1]
cat("\n-- Regularization (14,000 members)\n")
cat(sprintf("lasso AUC %.3f, keeps %d of %d features: %s\n", auc_of(test$baby_next90, p_lasso),
            length(lasso_kept), length(X_names), paste(lasso_kept, collapse = ", ")))
cat(sprintf("ridge AUC %.3f\n", auc_of(test$baby_next90, as.numeric(predict(cv_ridge, xt, s = "lambda.1se", type = "response")))))

set.seed(8)
small <- train[sample(nrow(train), 800), ]
xs <- model.matrix(fml, small)[, -1]
lg_s <- suppressWarnings(glm(fml, data = small, family = binomial))
cvl_s <- cv.glmnet(xs, small$baby_next90, family = "binomial", alpha = 1)
cvr_s <- cv.glmnet(xs, small$baby_next90, family = "binomial", alpha = 0)
kept_s <- rownames(coef(cvl_s, s = "lambda.min"))[as.numeric(coef(cvl_s, s = "lambda.min")) != 0][-1]
cat("\n-- Regularization (800 members)\n")
cat(sprintf("events in sample: %d\n", sum(small$baby_next90)))
cat(sprintf("logistic train AUC %.3f, test AUC %.3f\n", auc_of(small$baby_next90, fitted(lg_s)),
            auc_of(test$baby_next90, suppressWarnings(predict(lg_s, test, type = "response")))))
cat(sprintf("lasso test AUC %.3f, keeps %d features: %s\n",
            auc_of(test$baby_next90, as.numeric(predict(cvl_s, xt, s = "lambda.min", type = "response"))),
            length(kept_s), paste(kept_s, collapse = ", ")))
cat(sprintf("ridge test AUC %.3f\n",
            auc_of(test$baby_next90, as.numeric(predict(cvr_s, xt, s = "lambda.min", type = "response")))))

## 6. Calibration by decile of predicted probability
calib <- function(p, label) {
  d <- data.frame(p, y = test$baby_next90) %>% mutate(decile = ntile(p, 10)) %>%
    group_by(decile) %>% summarise(predicted = mean(p), actual = mean(y), .groups = "drop")
  d$model <- label; d
}
cal <- rbind(calib(p_logit, "logistic"), calib(p_rf, "random forest"), calib(p_gb, "boosting"))
cat("\n-- Calibration, top three deciles\n")
print(cal %>% filter(decile >= 8) %>% mutate(across(c(predicted, actual), ~ round(.x, 3))), n = 20)
png("figures/fig5_2_calibration.png", width = 1600, height = 1100, res = 220)
print(ggplot(cal, aes(predicted, actual, shape = model)) + geom_abline(linetype = 2) +
        geom_point() + geom_line(aes(group = model)) +
        labs(x = "Average predicted probability (decile)", y = "Share who bought baby products", shape = NULL) +
        theme_minimal())
invisible(dev.off())

## 7. Choosing a threshold with costs
# Value counts every buyer reached as $60 won, which assumes the mailing causes the purchase.
# This is the value of a targeting rule under that assumption, not measured profit (see Chapter 8).
cost_mail <- 2; value_buyer <- 60
value_at <- function(p, thr) {
  mail <- p >= thr
  sum(test$baby_next90[mail]) * value_buyer - sum(mail) * cost_mail
}
cat("\n-- Mailing value on the 6,000 test members (boosting scores)\n")
for (thr in c(0.5, 0.2, cost_mail / value_buyer, 0.01)) {
  cat(sprintf("threshold %.3f: mail %4d, reach %3d of %d buyers, value $%s\n", thr,
              sum(p_gb >= thr), sum(test$baby_next90[p_gb >= thr]), sum(test$baby_next90),
              format(round(value_at(p_gb, thr)), big.mark = ",")))
}

## 8. Variable importance and partial dependence
imp <- sort(rf$variable.importance, decreasing = TRUE)
cat("\n-- Permutation importance (random forest), top 8\n"); print(round(head(imp, 8), 5))
pd <- function(var, grid) {
  sapply(grid, function(v) { d <- test; d[[var]] <- v; mean(predict(rf, d)$predictions[, "1"]) })
}
age_grid <- seq(20, 70, 5); lot_grid <- 0:5
pd_age <- pd("age", age_grid); pd_lot <- pd("lotion_unscented", lot_grid)
cat("\n-- Partial dependence\n")
print(data.frame(age = age_grid, avg_prediction = round(pd_age, 3)))
print(data.frame(lotion_unscented = lot_grid, avg_prediction = round(pd_lot, 3)))
png("figures/fig5_3_partial_dependence.png", width = 1800, height = 900, res = 220)
par(mfrow = c(1, 2), mar = c(4.5, 4.5, 1, 1))
plot(age_grid, pd_age, type = "b", xlab = "Age", ylab = "Average predicted probability")
plot(lot_grid, pd_lot, type = "b", xlab = "Unscented lotion purchases", ylab = "Average predicted probability")
invisible(dev.off())

## 9. The lotion coupon test
ct <- read.csv("data/lotion_coupon_test.csv")
tt <- ct %>% group_by(coupon) %>% summarise(members = n(), lotion = mean(lotion_after),
                                              baby_rate = mean(baby_next90), .groups = "drop")
cat("\n-- Lotion coupon test\n"); print(tt %>% mutate(across(c(lotion, baby_rate), ~ round(.x, 4))))
pt <- prop.test(c(sum(ct$baby_next90[ct$coupon == 1]), sum(ct$baby_next90[ct$coupon == 0])),
                c(sum(ct$coupon == 1), sum(ct$coupon == 0)))
cat(sprintf("difference in baby purchase rate %.4f, 95%% interval %.4f to %.4f\n",
            -diff(pt$estimate), pt$conf.int[1], pt$conf.int[2]))

write.csv(data.frame(member_id = test$member_id), "data/test_ids.csv", row.names = FALSE)
saveRDS(list(p_logit = p_logit, p_rf = p_rf, p_gb = p_gb, p_lasso = p_lasso, test_ids = test$member_id),
        "data/classify_scores.rds")
