# translate_prediction.R
# Chapter 5: the R translation of the Python analysis (python/ch05_main.py), shown in the
# section "Same Analysis in R". Run from inside the prediction folder:  Rscript translate_prediction.R
# Uses the stored split, fold, sample800 and random_fold columns, so both languages use the same rows.
## ---- book: translate ----
suppressMessages({library(rpart); library(glmnet); library(ranger); library(gbm)
                  library(pROC); library(forecast)})
members <- read.csv("data/members.csv")
X_names <- setdiff(names(members), c("member_id", "baby_next90", "split", "fold", "sample800"))
fml <- reformulate(X_names, "baby_next90")
train <- members[members$split == "train", ]; test <- members[members$split == "test", ]
auc_of <- function(p) as.numeric(auc(roc(test$baby_next90, p, quiet = TRUE)))

logit <- glm(fml, data = train, family = binomial)                 # logistic regression
p_logit <- predict(logit, test, type = "response")
print(table(predicted = as.integer(p_logit >= 0.5), actual = test$baby_next90))
cat(sprintf("logistic AUC %.3f\n", auc_of(p_logit)))

cv_auc <- function(depth) {                                        # depth sweep on the stored folds
  p <- numeric(nrow(train))
  for (k in 1:5) {
    f <- rpart(fml, data = train[train$fold != k, ], method = "class",
               control = rpart.control(cp = 0, maxdepth = depth, minsplit = 10, xval = 0))
    p[train$fold == k] <- predict(f, train[train$fold == k, ])[, 2]
  }
  as.numeric(auc(roc(train$baby_next90, p, quiet = TRUE)))
}
best <- which.max(sapply(1:12, cv_auc))
tree <- rpart(fml, data = train, method = "class",
              control = rpart.control(cp = 0, maxdepth = best, minsplit = 10, xval = 0))
cat(sprintf("tree depth %d: test AUC %.3f\n", best, auc_of(predict(tree, test)[, 2])))

xm <- model.matrix(fml, train)[, -1]; xt <- model.matrix(fml, test)[, -1]
lasso <- cv.glmnet(xm, train$baby_next90, family = "binomial", foldid = train$fold)
b <- coef(lasso, s = "lambda.1se")[-1, 1]                          # one-standard-error rule
cat(sprintf("lasso AUC %.3f, keeps %d: %s\n", auc_of(as.numeric(predict(lasso, xt, s = "lambda.1se"))),
            sum(b != 0), paste(names(b)[b != 0], collapse = ", ")))

rf <- ranger(fml, data = transform(train, baby_next90 = factor(baby_next90)),
             probability = TRUE, num.trees = 500, seed = 5)
p_rf <- predict(rf, test)$predictions[, "1"]
set.seed(55)
gb <- gbm(fml, data = train, distribution = "bernoulli", n.trees = 1500,
          interaction.depth = 3, shrinkage = 0.02, cv.folds = 5)
n_trees <- gbm.perf(gb, method = "cv", plot.it = FALSE)
p_gb <- predict(gb, test, n.trees = n_trees, type = "response")
top <- rank(p_rf, ties.method = "first") > 5880                    # the 120 highest forest scores
cat(sprintf("forest AUC %.3f (top 120: predicted %.3f, bought %.3f); boosting (%d trees) AUC %.3f\n",
            auc_of(p_rf), mean(p_rf[top]), mean(test$baby_next90[top]), n_trees, auc_of(p_gb)))

wk <- read.csv("data/weekly_sales.csv")
wk$lag1 <- c(NA, head(wk$sales, -1)); wk$lag52 <- c(rep(NA, 52), head(wk$sales, -52))
mape <- function(a, f) 100 * mean(abs(a - f) / a)
hold <- wk[wk$week > 156, ]; y_tr <- ts(wk$sales[wk$week <= 156], frequency = 52)
xr <- function(f, woy) cbind(f, w47 = woy == 47, w51 = woy == 51, w52 = woy == 52)
xreg <- xr(fourier(y_tr, K = 4), wk$week_of_year[1:156])          # yearly cycle, holiday weeks
reg <- tslm(log(y_tr) ~ trend + xreg)
x_h <- xr(fourier(y_tr, K = 4, h = 52), hold$week_of_year); colnames(x_h) <- colnames(xreg)
reg_fc <- exp(forecast(reg, newdata = data.frame(xreg = I(x_h)))$mean)
ets_fc <- forecast(stlf(y_tr, h = 52, method = "ets"))$mean
d <- wk[!is.na(wk$lag52), ]; feats <- sales ~ week + week_of_year + lag1 + lag52
forest <- ranger(feats, data = d[d$week <= 156, ], num.trees = 500, seed = 9)
rf_fc <- numeric(52); prev <- wk$sales[156]
for (i in 1:52) {                                                  # last week's sales from the forecast
  row <- hold[i, ]; row$lag1 <- prev
  rf_fc[i] <- prev <- predict(forest, row)$predictions
}
cv_pred <- numeric(nrow(d))
for (k in 1:5) {                                                   # the stored random folds of weeks
  f <- ranger(feats, data = d[d$random_fold != k, ], num.trees = 500, seed = k)
  cv_pred[d$random_fold == k] <- predict(f, d[d$random_fold == k, ])$predictions
}
cat(sprintf("2025 error: regression %.2f%%, decomposition + smoothing %.2f%%, forest %.2f%%; forest random 5-fold CV %.2f%%\n",
            mape(hold$sales, reg_fc), mape(hold$sales, ets_fc), mape(hold$sales, rf_fc),
            mape(d$sales, cv_pred)))
## ---- end ----
