# Chapter 15: Where and How Should We Sell?

Wexcombe Restaurant Supply is a fictional firm. City coordinates and 2020 populations are real
(as listed in Wikipedia's "List of United States cities by population", accessed 2026-12-02);
truckloads, the call test, and the response curves are simulated (seed 9091).

The data in data/ were simulated once, and the simulation script is not part of these files.
Run from inside this folder, in order:

    Rscript ch09_coverage.R      # density by city
    Rscript ch09_location.R      # one, two, three centers; flat-earth comparison
    Rscript ch09_routing.R       # nearest neighbor, 2-opt, exact (Held-Karp)
    Rscript ch09_calls.R         # response curves and call allocation
    Rscript ch09_figures.R       # figures/fig9_1..fig9_3
    python3 ch09_translation.py  # Python translation and its differences

ch09_functions.R holds the shared functions (haversine, flat-earth distance, objectives,
routing heuristics, the exact tour solver, response curve, dynamic-programming allocation).
data/accounts_truth.csv holds the true response curves for the worked example.

Added in the Chapter 15 revision (run from inside this folder):

    Rscript store_choice.R         # Huff model: estimation, new-store forecast, Figure 15.2 (seed 15151)
    Rscript territories_size.R     # territory balancing (Figure 15.5) and sales force size (seeds 15153, 15154)
    Rscript quota_timing.R         # quarterly quota plan that shifts orders (Figure 15.6, seed 15152)
    Rscript lead_scoring.R         # lead score with a leaked predictor (seed 15155)
    python3 translation_additions.py   # Python versions of the Huff and lead models

Python first (Chapter 15 is now Python first, with R as the translation). Run from inside this folder:

    python3 python/ch15_main.py      # every analysis in the chapter; writes Figures 15.1 to 15.6 as
                                     # figures/fig15_1_sites_py.png ... fig15_6_quota_py.png (the images
                                     # in the chapter)
    Rscript r/ch15_translation.R     # the same analysis in R (section "Same Analysis in R")
    Rscript python_first_data.R      # one-time: stored the k-means blocks (data/counties.csv, column block)
                                     # and the 300 sales-force accounts (data/salesforce_accounts.csv)

The code pieces shown in the chapter are verbatim slices of python/ch15_main.py. Random starts
(multistart searches, random 2-opt tours) use numpy seeds 92 to 95, so their counts differ from R's.
ch09_translation.py and translation_additions.py are the old Python translations, kept for reference
and superseded by python/ch15_main.py. The figures without _py in their names (fig9_*, fig15_1_sites.png,
fig15_2_huff.png, fig15_3_tours.png, fig15_4_response.png, fig15_5_territories.png, fig15_6_quota.png)
are older versions from the R scripts or earlier Python drafts; the chapter uses the _py files.
