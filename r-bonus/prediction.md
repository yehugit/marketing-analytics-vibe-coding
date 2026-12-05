# Chapter 5. Prediction and Machine Learning: What Will Happen Next?

## Same Analysis in R (bonus material)

This section was moved from the printed book. It repeats the chapter's analysis in R and explains where the two languages differ. Data files are in the chapter's data folder.

Python's tools dominate machine learning practice, but R has mature equivalents for everything in this chapter. Because the test set, the training folds, the 800-member sample, and the random folds of weeks are stored in the data, the two languages work with exactly the same rows. Any difference that remains comes from the methods themselves.

> **Prompt**
>
> Translate the Linden Hill classification and forecasting analyses into R, using the split, fold, and random_fold columns. Report the logistic regression's confusion matrix and area under the curve, the tree depth chosen by cross-validation and its test area, the variables a lasso keeps under the one-standard-error rule, the test areas of the random forest and of boosting, the forest's predicted and actual purchase rates among its 120 highest-scoring members, the 2025 errors of the regression, decomposition, and forest forecasts, and the random five-fold cross-validated error of the weekly forest.

```r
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
```

```text
         actual
predicted    0    1
        0 5680  283
        1   11   26
logistic AUC 0.703
tree depth 6: test AUC 0.651
lasso AUC 0.699, keeps 6: age, lotion_unscented, supplements, soap_scent_free, cotton_balls, washcloths
forest AUC 0.743 (top 120: predicted 0.454, bought 0.608); boosting (584 trees) AUC 0.751
2025 error: regression 2.51%, decomposition + smoothing 2.86%, forest 5.17%; forest random 5-fold CV 2.74%
```

**Table 5.4.** Linden Hill results in Python and R

| Quantity | Python | R | Truth or honest benchmark |
|---|---|---|---|
| Logistic regression, test area under the curve | 0.703 | 0.703 (same coefficients) | Ceiling with true probabilities 0.866 |
| Logistic regression at 0.5: buyers found, missed | 26, 283 | 26, 283 | 309 buyers in the test set |
| Tree depth chosen by cross-validation, test area under the curve | 6, 0.649 | 6, 0.651 |  |
| Lasso, one-standard-error rule: variables kept (of 31), test area under the curve | 6, 0.700 | 6 (the same six), 0.699 | 7 true signals |
| Random forest, test area under the curve | 0.745 | 0.743 |  |
| Random forest, 120 highest scores: predicted vs. bought | 0.450 vs. 0.592 | 0.454 vs. 0.608 |  |
| Boosting: trees chosen, test area under the curve | 319, 0.756 | 584, 0.751 |  |
| 2025 error, trend plus seasonal regression | 2.51% | 2.51% |  |
| 2025 error, seasonal decomposition with exponential smoothing | 3.44% | 2.86% |  |
| 2025 error, random forest with lags | 5.89% | 5.17% | Seasonal naive 4.73% |
| Weekly forest, random 5-fold error | 2.85% | 2.74% |  |

The logistic regression matches exactly. Both languages find the same maximum-likelihood coefficients on the same 14,000 members, so the predicted probabilities agree to ten decimal places, and the confusion matrix and area under the curve are identical. The trend-plus-seasonal regression forecast matches for the same reason. So do the seasonal naive forecast and the accuracy of predicting no for everyone, which are arithmetic.

The forests agree closely on ranking, with test areas of 0.745 in Python and 0.743 in R, even though their defaults differ. R's ranger probability forests do not split a node with fewer than 10 members, while scikit-learn keeps splitting until its leaves are pure. Fully grown trees give a coarser set of scores: the 6,000 test members receive only 226 distinct values in Python. Both forests underpredict their 120 highest-scoring members by a similar margin. Different defaults producing nearly the same answer is reassuring; it means the result does not hinge on a setting nobody chose.

The tree, the lasso, and boosting differ slightly, for reasons of algorithm rather than language. The two tree programs stop growing under different rules and break ties between splits differently, so their depth-6 trees differ, though cross-validation picks depth 6 in both. With the same folds and the same one-standard-error rule, the two lassos keep the same six variables. R's lasso standardizes the inputs on its own; the Python prompt had to ask for it, and without scaling an input measured in dollars is penalized very differently from one measured in counts. Boosting differs most. R's gbm draws its own five folds and, by default, fits each tree to a random half of the training data, while the Python version fits every tree to all of it. R chooses 584 trees and Python 319, and their test areas differ by 0.005.

The forecasting rows differ wherever a method is random or built differently. R's seasonal decomposition chooses its smoothing model automatically, while the Python code fixes a damped trend, and the errors are 2.86 and 3.44 percent. The forests differ in how far their trees grow and in their random draws, so their 2025 forecasts miss by 5.17 and 5.89 percent. Every conclusion survives the translation: random folds promise about half the error the forest delivers, both forests lose to the seasonal naive forecast, and the regression wins in both languages. One Python default deserves a warning. scikit-learn's KFold does not shuffle unless asked, so its five folds are contiguous blocks of weeks. That gives 3.59 percent, less optimistic than random folds but still trained on later weeks to predict earlier ones; only time-ordered folds, which give 5.64 percent, ask the right question.
