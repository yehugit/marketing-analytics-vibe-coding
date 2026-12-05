# Chapter 8: Whom Should We Target?

Fictional company: Thistlewood Pantry (online specialty food and cookware). All data simulated.

The chapter's main code is Python: `python3 python/ch08_main.py` runs every code block of the chapter in order, computes the numbers the prose states, and writes Figures 8.1 to 8.3 as figures/fig8_*_py.png, the versions in the book (the R scripts fig8_1_8_3.R and fig8_2_holdout.R write the same names without _py; random forest: scikit-learn, seed 11; random benchmarks: numpy default_rng seeds 3 and 2). The R translation of the section "Same Analysis in R" is `Rscript ch08_translation.R`.

Random draws stored in the data (so that Python and R use the same rows; written by add_stored_draws.R, exactly as the R scripts drew them):
- test_mailing.csv, column `half`: "build" or "eval", the model-building and evaluation halves of the test, drawn within the mailed and held-out groups (set.seed(808), as in targeting_models.R; identical to data/split.csv).
- customers.csv, columns `resort_a` and `resort_b`: each customer's row position in two randomly re-sorted copies of the customer table (set.seed(1), as in ch06_rfm.R), used only to show that quintile scores with ties depend on row order.
If the data are ever regenerated, the new files lack these columns; `Rscript add_stored_draws.R` (from this folder) stores them again.

Run everything from this folder (the chapter folder); all paths are relative to it (data/..., figures/...).

The R pipeline, in order:
1. `Rscript add_stored_draws.R`   - stores the random draws above in data/test_mailing.csv and data/customers.csv (only needed after the data are regenerated)
2. `Rscript ch06_rfm.R`          - quintile scores, tie problem, cell decisions, held-out comparison
3. `Rscript fig8_2_holdout.R`    - Figure 8.2
4. `Rscript targeting_models.R`  - propensity models (logistic, random forest), gains, uplift models (two-model and interaction), Qini, true profit of each rule (Table 8.1)
5. `Rscript fig8_1_8_3.R`        - Figures 8.1 and 8.3
6. `Rscript ch06_recommend.R`    - item-based recommender, leaked versus held-out evaluation, benchmarks
7. `Rscript mf_recommend.R`      - matrix factorization recommender, choice of rank
8. `Rscript ch06_baskets.R`      - support, confidence, lift; display experiment
9. `python3 ch06_translation.py` and `python3 targeting_models.py` - the earlier Python translation (kept for reference; superseded by python/ch08_main.py)
10. `python3 python/control_size_repeats.py` - redraws the test mailing 40 times at 20 and 50 percent held out and writes the true profit of each targeting rule to data/control_size_repeats.csv, the numbers the chapter prints (about 5 seconds; reads N_REPS, default 40). R bonus: `Rscript control_size_repeats.R` does the same with R's random draws and writes data/control_size_repeats_r.csv; given the same draws the two scripts agree to the cent, so their results differ only in which 40 mailings were drawn

data/test_mailing_holdout20.csv (Exercise 16) is the October test as it comes out with 20 percent held out (4,811 mailed, 1,189 held out), with its own `half` column; the purchase histories are the same as in the chapter's files. Exercise 16 is done in Python with it in place of test_mailing.csv.

True values: data/truth_customers_reader.csv holds each customer's true chance of ordering without the catalog (p_base), true uplift (p_lift) and true ordering rate in orders per year (rate, for Exercise 17), from the simulation. targeting_models.R, control_size_repeats.R, python/control_size_repeats.py and python/ch08_main.py read it for the truth comparisons (Table 8.1 and the What Went Wrong boxes).

Packages: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib (Python; mlxtend only for the older translation and Exercise 11); dplyr, ggplot2, randomForest (R).
The arules package is the usual R tool for association rules; this chapter computes pairs with dplyr so each step is visible.
Script file names beginning ch06_ date from the chapter's earlier numbering.
