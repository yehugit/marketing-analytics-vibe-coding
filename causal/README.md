# Chapter 17: What Caused That? (causal)

The chapter is Python first. Open this folder in Visual Studio Code (or a terminal) and run everything from here; every path is relative to it (data/ for data files, figures/ for figures).

The data in data/ were simulated once (all firms and numbers are invented); the simulation script is not part of these files. data/truth.csv holds the true values the chapter states, and data/coupon_true_effects.csv the true coupon effect for each member; the chapter's code reads both to compare its estimates with the truth.

1. `python3 python/ch17_main.py` - the chapter's main code, one section per code block in reading order: remodel difference-in-differences and event studies, staggered app rollout (two-way fixed effects and group-time effects), Westbury synthetic control with placebo test, gold-status regression discontinuity, coupon T-learner with calibration and targeting, and an econml causal forest.
2. `Rscript r/ch17_translation.R` - the condensed R translation shown in "Same Analysis in R".
3. `python3 python/ch17_figures.py` - Figures 17.1 to 17.3 as shown in the book: figures/fig17_1_event_study_py.png, fig17_2_synthetic_py.png, fig17_3_discontinuity_py.png (1600 x 1000 pixels, white background). `Rscript figures_causal.R` draws the same figures in R (deterministic results, identical in both languages).

data/coupon_test.csv has a column split ("train"/"test") marking the T-learner's training and held-out members. It was generated once in R exactly as analysis_causal.R draws it (set.seed(17); sample(nrow(cp), nrow(cp) / 2) after merging with coupon_true_effects.csv), so both languages use the same members.

Older scripts kept for reference: analysis_causal.R (the former main R analysis) and translate_causal.py (the former Python translation, superseded by python/ch17_main.py).

Python: pandas, numpy, statsmodels, scipy, scikit-learn, econml. R packages: dplyr, ggplot2, tidyr, sandwich, lmtest, quadprog, ranger, grf.
The difference-in-differences, synthetic control and regression discontinuity methods are implemented directly in both languages; the causal forest uses econml in Python and grf in R (different algorithms and random draws, so their numbers differ).
