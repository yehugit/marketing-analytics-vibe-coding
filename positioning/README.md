# Chapter 7: Positioning (perceptual maps)

Run everything from this folder (open it in Visual Studio Code). Paths are relative to it.

- python/ch07_main.py: the chapter's Python code, in the order printed in the book. It also writes figures/fig7_maps.csv, the data behind the live map charts. Run: `python python/ch07_main.py`
- python/ch07_factor.py: factor analysis of the individual ratings (section "The Opinions Behind the Ratings"), including the response-style check and Figure 7.4 (figures/fig7_4_factor_maps_py.png). Run: `python python/ch07_factor.py`
- python/ch07_maxdiff.py: best-worst scaling (section "What Matters Most: Best-Worst Scaling"), including Figure 7.6 (figures/fig7_6_bestworst_py.png). Run: `python python/ch07_maxdiff.py`
- python/ch07_brand.py: brand health tracking (section "Is the Brand Getting Stronger? Tracking Brand Health"): raw versus age-weighted awareness, the funnel by period, the check against the truth, and the tracker chart (figures/fig7_6_brand_tracker_py.png, Figure 7.7 in the book). Run: `python python/ch07_brand.py`
- maxdiff_ch07.R: the R translation of the best-worst model ("Best-Worst Scaling in R").
- factor_ch07.R: the R translation of the factor analysis ("Factor Analysis in R").
- python/ch07_translation_check.py: checks the Python results against the R translation.
- translation_ch07.R: the code in "Same Analysis in R".
- analysis_ch05.R, analysis_ch07_joint.R, analysis_ch07_switching.R, analysis_ch07_text.R: earlier R versions of the analyses, kept for reference. Their maps are saved as figures/*_r.png.
- figures/fig7_map_data.R: earlier R script for the map data (superseded by python/ch07_main.py).
- sim_ch05.R, sim_ch07_reviews.R, sim_ch07_switching.R: simulations that generated the data files.
- translate_ch05.py, translate_ch07_text.py: earlier Python translations, superseded by python/ch07_main.py.
- data/: brand_shares.csv, dissimilarity.csv, preferences.csv, purchases.csv, ratings.csv, reviews.csv, importance.csv and maxdiff.csv (best-worst study), maxdiff_truth.csv (true feature scores the chapter checks against), and true_positions.csv (the simulation's true brand positions, which the chapter compares against). Brand tracker files: tracker.csv (one row per respondent: month, age group, aware, consider, prefer), age_shares.csv (each age group's share of sparkling water drinkers, the weighting target), and tracker_truth.csv (true monthly awareness, consideration, and preference among all drinkers).
