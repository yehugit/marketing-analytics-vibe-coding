# Chapter 14: Do Promotions Pay?

Run everything from this folder (the chapter folder), in order; all paths are relative to it (data/..., figures/...).

1. Data (simulated; two worlds that share random draws, with and without Cindervale's promotions): data/store_weeks.csv, data/panel_purchases.csv, data/true_decomposition.csv (the true decomposition of the bump and the true two-year change in each brand's bags, from the simulation), data/true_elasticity_shares.csv and data/store1_cindervale_without_promotions.csv (the one series Figure 14.1 draws from the second world).
2. `Rscript analysis_promotions.R` naive bump, moving-median baseline, post-promotion regressions, decomposition versus truth, profitability, Figure 14.1 in R (figures/fig14_1_bump_and_dip.png).
3. `Rscript panel_evidence.R` household panel evidence and the two decompositions.
4. `Rscript coupon_test.R` the digital coupon test with a randomized holdout (writes data/coupon_test.csv).
5. `python3 python/ch14_main.py` main analysis in Python (the chapter's code blocks, Figure 14.1, the data-shape checks behind Figures 14.2 and 14.3). Everything reads the reader data in data/; Figure 14.1 is saved as figures/fig14_1_bump_and_dip_py.png.
6. `Rscript translate_promotions.R` R translation ("Same Analysis in R", Table 14.8). translate_promotions.py is the superseded Python translation from the R-first draft.
