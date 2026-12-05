# Chapter 12: What Should We Charge?

Python first (book revision, December 2026): python/ch12_main.py is the chapter's main code. Run it from this folder, the chapter folder (python3 python/ch12_main.py); it needs pandas, numpy, scipy, statsmodels, matplotlib and linearmodels (pip install linearmodels). Every code block and printed output in the chapter comes from it, and it writes figures/fig12_1_price_units_py.png, fig12_3_maker_profit_py.png and fig12_4_reaction_py.png (the images now in the doc for Figures 12.1, 12.3 and 12.4). r_translation/ch12_translation.R is the "Same Analysis in R" section (needs AER). The R scripts below are the earlier R-first version, kept for reference; ch08_translation.py is superseded by python/ch12_main.py.

(Earlier title: Chapter 8: What Should We Charge?)

All data are simulated for a fictional firm, Cobbleford Creamery. Run every script from this folder (the chapter folder); all paths are relative to it (data/..., figures/...). The scripts that simulated the data files are not part of this folder; the data in data/ are the files the chapter uses.

1. Data: data/cobbleford_weekly.csv (156 weeks of pint prices, unit costs, temperature, and sales) and data/maker_price_test.csv (40-week price test of the ice cream maker).
2. ch08_demand.R: the opening analysis, the semi-log planted error, log-log demand, prices that respond to demand, and the cost-driven estimate.
3. ch08_optimize.R: grid search and optimize() for pints, cost pass-through, the maker's two profit peaks, and tie-in pricing with pod profit.
4. ch08_figures.R: Figures 8.1 and 8.2.
5. ch08_translation.py: the same analyses in Python (statsmodels, scipy).

R packages: dplyr, ggplot2. Python: numpy, pandas, statsmodels, scipy.
The two-step estimate in ch08_demand.R gives the right elasticity, but the second stage's OLS standard errors are invalid for instrumental variables (here 0.081 against a correct 0.136), so the script prints the two-step estimates alone and takes inference from ivreg() in the AER package with heteroskedasticity-robust (HC1) standard errors. Residual week-to-week correlation is -0.05, so Newey-West errors are not larger. Packages: AER, sandwich, lmtest.

Added in the Chapter 12 revision (book reorganized; this folder was Chapter 8):

6. Data: data/boardwalk_cones.csv (two cone stands on a boardwalk) and data/harrowgate_nights.csv (Harrowgate Inn); the chapter's analyses of both are in python/ch12_main.py.
7. figures_competition.R: the R version of the reaction-function figure, from data/competition_results.rds.
8. price_learning.R: learning demand while pricing (always the best guess versus a varied price, 1,000 simulated runs) and segment prices for new and returning customers.

Figure numbers in the text: 8.1 and 8.2 are now Figures 12.1 and 12.2 (files fig8_1_*.png and fig8_2_*.png keep their old names).
