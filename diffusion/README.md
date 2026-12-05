# Chapter 11: How Will It Spread?

The chapter is Python first. Run every script from inside this folder (the chapter folder); all paths are relative to it (data/..., figures/...).

Main code (what the chapter shows):
- `python3 python/ch11_main.py` - Bass fits (nine months, Table 11.1, 300 simulated launches), forecasting by analogy, generalized Bass, Stridewell person-week file and logit models (Table 11.2, Figure 11.3), seeding campaign on data/referral_network.csv, and Figures 11.1, 11.2 and 11.4 (figures/fig11_1_nine_month_forecast_py.png, figures/fig11_2_estimates_by_months_py.png, figures/fig11_3_seeding_py.png; these are the images in the chapter). Writes data/estimates_by_months.csv and data/seeding_results.csv (the seeding results the chapter reports and Exercises 6 and 8 read). Needs networkx. Takes a few minutes (betweenness and 800 campaign runs).

Same Analysis in R:
- `Rscript ch11_same_analysis_in_r.R` - the Bass fit translated into R (18 and 48 months), plus the checks reported in that section (nine and twelve months, no starting values, one Stridewell model).

Data-generating scripts (R; do not rerun unless you mean to regenerate the data):
1. `Rscript sim_bass.R` - Copperline's monthly adoptions (data/copperline_monthly.csv, data/copperline_truth.csv).
2. `Rscript sim_contagion.R` - Stridewell network and adoptions (needs igraph). data/stridewell_latent.csv holds the same true enthusiasm as data/stridewell_latent.rds, for Python.
3. `Rscript sim_seeding.R` - writes data/referral_network.csv (needs igraph). It also writes data/seeding_results_r.csv with R's campaign draws (80/192/187 incremental adopters); the Python file data/seeding_results.csv is not touched.

Earlier R versions of the main analysis (kept for reference; the chapter no longer shows them): fit_bass.R, analogy_and_gbm.R, analysis_contagion.R, person_week_checks.R, figures.R, translate_check_nostart.R. translate_bass.py was the old Python translation and is superseded by python/ch11_main.py. figures.R expects the old R columns of data/estimates_by_months.csv and reads data/seeding_results_r.csv; it writes the R versions of the figures (names without _py).
