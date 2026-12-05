# Chapter 4: What Drives Sales? (regression)

Run every script from inside this folder (open it in Visual Studio Code); paths in the code are data/... and figures/....

Data: data/weekly_sales.csv (120 stores x 52 weeks), data/store_year.csv (store averages in regular weeks, plus the flagship store S121), data/true_model.csv (the true parameters from the simulation, stated and read in the chapter).

- add_sample_columns.R: adds sample_1 to sample_10 (0/1) to data/weekly_sales.csv, the ten random samples of 400 store-weeks used in the collinearity section (drawn once with set.seed(4142), exactly as analysis_regression.R drew them before). Run once; other columns unchanged.
- python/ch04_main.py: the chapter's main code in Python (every prompt's code, plus the numbers the prose states) and Figures 4.2 to 4.4 as shown in the book (figures/fig4_2_residuals_py.png, fig4_3_price_display_py.png, fig4_4_ad_extrapolation_py.png).
- translate_regression.R: the R translation of the interaction model shown in "Same Analysis in R", plus checks of the two array-style pitfalls in R.
- analysis_regression.R: the earlier R version of every analysis and number in the chapter; it writes the earlier R figures figures/fig4_1_residuals.png, fig4_2_ad_extrapolation.png and fig4_3_interaction.png (no longer in the book). Its residual table and residual plot use the interaction model where the chapter now uses the log model without the interaction.
- translate_regression.py: the earlier Python translation (statsmodels), including the two plausible translations that go wrong.

R packages: dplyr, ggplot2. Python: numpy, pandas, statsmodels, matplotlib, pillow.
