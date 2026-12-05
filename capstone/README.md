# Chapter 21: Putting It All Together (capstone)

Simulated weekly data for Larchmont Roasters, a fictional coffee brand: 156 weeks of sales and
spending on TV, search, social, and display, with price and a holiday flag. Amounts in $ thousands.

## Main analysis (Python)

Run from inside this folder (Python 3 with numpy, pandas, scipy, matplotlib):

    python python/ch21_main.py      # about 5 to 10 minutes

The script holds every code block shown in the chapter, in reading order (marked BLOCK 1 to
BLOCK 10; BLOCK 8 and BLOCK 9 print the plans in Table 21.3), followed by other numbers quoted in
the text and the two figures (figures/fig21_1_search_follows_demand_py.png and
figures/fig21_2_search_curves_py.png, which are Figures 21.2 and 21.3 in the text). It writes
data/bootstrap_python.csv and data/fits_python.npz.

data/truth_params.csv holds the true response curves used to simulate the data. Because the data
are simulated, the chapter prints the truth and compares each model with it; in real work the
truth is never known.

Random steps: the residual bootstrap uses seed 2123 and the Metropolis sampler seed 2124
(200,000 steps, the first third dropped, every 50th kept). Their results differ from the R
versions below, which use R's random numbers and a 60,000-step chain.

## Same analysis in R

    Rscript ch21_same_analysis_in_r.R   # the season model, faithful and default fits (Table 21.4)

The data in data/ were simulated once, and the simulation script is not part of these files.
The original R scripts are kept and still run, in this order: geo_experiments.R, mmm_capstone.R, bootstrap_capstone.R (about
5 to 8 minutes), bayes_capstone.R, allocate_capstone.R, share_capstone.R, opening_capstone.R,
figures_capstone.R (ggplot versions of the two figures, written as figures/*_r.png). Shared
functions are in mmm_functions.R. allocation_check_ch21.R checks the R allocation with a
constrained solver. The scripts read the truth from data/truth_params.csv.

translate_capstone.py is the earlier Python translation of the season model, superseded by
python/ch21_main.py. exercise_fit.txt is the output used in Exercise 9.
The Bayesian model is hand-coded (penalized likelihood plus random-walk Metropolis); Google's
Meridian and Meta's Robyn are described in the text but not used.
