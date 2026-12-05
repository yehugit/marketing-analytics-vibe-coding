# Chapter 5: What Will Happen Next? (prediction)

Run every script from inside this folder (open it in Visual Studio Code); paths in the code are data/... and figures/....

Data: `data/members.csv` (20,000 loyalty members), `data/lotion_coupon_test.csv` (4,000 members in a randomized coupon test), and `data/weekly_sales.csv` (208 weeks, 2022-2025), simulated (seed 5005).

1. `Rscript analysis_classify.R` fits and judges the classifiers (logistic regression, trees, lasso and ridge, random forest, gradient boosting), calibration, thresholds, importance, partial dependence, and the coupon test. Writes Figures 5.1 to 5.3 and `data/test_ids.csv`.
2. `Rscript analysis_forecast.R` forecasts weekly sales and shows the random cross-validation trap. Writes Figure 5.4.
3. `python3 python/ch05_main.py` is the chapter's main code (Python first; about 10 to 15 minutes). Every code block in the doc is marked `## ---- book: <name>` in it. Writes figures/fig5_4_depth.csv, fig5_6_partial_dependence.csv and fig5_7_forecast.csv, figures/fig5_5_calibration.csv (the rows of the live Figure 5.5 chart) and data/classify_scores_python.csv. Then `python3 python/ch05_figures.py` draws Figures 5.4, 5.6 and 5.7 from those CSV files (figures/fig5_4_depth_py.png, fig5_6_partial_dependence_py.png, fig5_7_forecast_py.png, the images in the doc). figures/fig5_roc.csv holds the rows of the live Figure 5.1 and 5.2 charts (confusion matrix and ROC curves).
4. `Rscript translate_prediction.R` is the R translation shown in "Same Analysis in R" (Table 5.4).
5. `Rscript add_split_columns.R` regenerated, once, the random draws as stored columns: in data/members.csv `split` (train/test; the 6,000 test members of analysis_classify.R, set.seed(505)), `fold` (1-5 for training members, set.seed(51)), `sample800` (1 for the 800-member sample, set.seed(8)); in data/weekly_sales.csv `random_fold` (1-5 for weeks 53-208, set.seed(51)).
6. `translate_prediction.py` is the earlier Python translation (from the R-first edition), kept for reference.

Packages: dplyr, tidyr, ggplot2, rpart, ranger, gbm, glmnet, pROC, forecast; Python: pandas, numpy, statsmodels, scikit-learn, matplotlib.
