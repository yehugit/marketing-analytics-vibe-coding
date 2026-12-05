# Chapter 16: Did It Work?

Run from this folder. Cobblemere Supply is a fictional retailer; all data are simulated.

| Script | Section | What it does |
|---|---|---|
| analysis_ch10.R | all | Every number in the chapter: daily looks, peeking simulation, power, sample ratio and balance checks, store test, coupon test, cell search, heterogeneity, profitability |
| figures_ch10.R | Stopping early; Many tests at once | figures/fig10_1_peeking.png, figures/fig10_2_cells.png |
| translate_ch10.py | Same Analysis in Python | scipy and statsmodels versions of the store test, proportion tests, and sample ratio check |

The data in data/ were simulated once, and the simulation script is not part of these files.

Order: Rscript analysis_ch10.R; Rscript figures_ch10.R; python3 translate_ch10.py

adaptive_ch16.R (Chapter 16 revision): monitoring rules (group sequential boundaries, always-valid p-value), the four-headline bandit comparison, and the seasonal banner test with inverse-probability weighting. Writes data/bandit_runs.rds, data/bandit_thompson_log.csv, data/banner_season.csv, data/banner_season_reps.rds, data/sequential_methods.csv, and figures/fig16_3_regret.png. Takes about three minutes.

## Python first (Chapter 16)

The chapter's main code is now Python; R is the translation.

| Script | Section | What it does |
|---|---|---|
| python/ch16_main.py | all analysis sections | Every code piece and printed output in the chapter body, in order. Writes figures/fig16_1_peeking_py.png, figures/fig16_2_cells_py.png, figures/fig16_3_regret_py.png. Seeds fixed (numpy default_rng 1003, 2011, 2010, 1606, 1601, 1602, 1603, 1605). Takes about four minutes. Output saved in python/ch16_main_output.txt. |
| translate_ch16.R | Same Analysis in R | R versions of the store test (Welch and equal-variance), sample size, coupon and checkout proportion tests (with and without continuity correction), sample ratio check, and cell interaction test. |

Run from this folder: python3 python/ch16_main.py; Rscript translate_ch16.R. The data files are not regenerated. adaptive_ch16.R, analysis_ch10.R, translate_ch10.py and the older R figures (fig10_*.png, fig16_3_regret.png) are kept for reference but superseded for Chapter 16.
