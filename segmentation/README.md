# Chapter 6: Who Are Our Customers? (segmentation)

Ferncastle Outfitters is a fictional retailer; all data are simulated.

Run from this folder, in order:

1. `Rscript ch04_simulate.R` - creates the data files in data/ (seed 4041)
2. `Rscript ch04_profiling.R` - group summaries, seasonal ratios, trip spending, row and column percentages
3. `Rscript ch04_clusters.R` - k-means (unscaled, scaled, log spending), choosing k, hierarchical clustering, data with no segments; writes data/r_kmeans_labels.csv and figures
4. `Rscript ch04_figures.R` - Figures 4.1, 4.2, and 4.5
5. `python3 ch04_python.py` - the same segmentation in scikit-learn, compared with R

R packages: dplyr, tidyr, ggplot2, cluster, mclust. Python: numpy, pandas, scikit-learn.

Figures: fig4_1_monthly_units.png (4.1), fig4_2_trip_spend.png (4.2), fig4_elbow_silhouette.png (4.3), fig4_dendrogram.png (4.4), fig4_5_segment_bubbles.png (4.5).

## Chapter 6 additions: mixtures, latent classes, embeddings
- sim_survey_purchases.R: simulates the attitude survey (data/ferncastle_survey.csv, truth in data/ferncastle_survey_truth.csv) and a year of purchases (data/ferncastle_products.csv, data/ferncastle_purchases.csv). Run after ch04_simulate.R.
- mixtures_embeddings.R: Gaussian mixtures with mclust (BIC by number of segments, membership probabilities), latent class analysis of the survey (EM written out in lca()), and the purchase embedding with lift-based naming. Writes figures/fig6_5_bic_by_g.png and figures/fig6_6_embedding.png.
- mixtures_python.py: scikit-learn GaussianMixture translation (BIC sign convention, covariance families, a collapsed component).

## Python first (Chapter 6 conversion)
The chapter's main code is now Python; R is the translation.
- python/ch06_main.py: every prompt's code in the chapter (numbered blocks), plus the numbers the prose states (marked (text)) and Figures 6.1 to 6.7 (figures/fig6_1_monthly_units.png, fig6_2_trip_spend.png, fig6_3_elbow_silhouette.png, fig6_4_dendrogram.png, fig6_5_mixture_bic.png, fig6_6_purchase_embedding.png, fig6_7_segment_bubbles.png). Writes data/py_kmeans_labels.csv. Run from this folder: `python3 python/ch06_main.py` (about 3 minutes). Random algorithms use random_state=0.
- python/ch06_figures_py.py: the book's Figures 6.1 to 6.7 as placed in the chapter (figures/fig6_*_py.png: larger type, white background, 1600 pixels wide); same data and random_state=0 as ch06_main.py. Run from this folder: `python3 python/ch06_figures_py.py`.
- Gaussian mixtures: every GaussianMixture fit uses random_state=0, which gives the book's BIC choice of eight segments; other seeds can choose a different count (seeds 3 and 4 give five and four).
- translate_segmentation.R: the "Same Analysis in R" code (k-means, comparison with the Python labels, mclust), run after the Python script.
- add_subsample_columns.R: stores the random subsamples behind the BIC-by-sample-size check as 0/1 columns subsample_250, subsample_500, subsample_1000 of data/ferncastle_customers.csv (set.seed(607) draws, as in mixtures_embeddings.R). Rerunning ch04_simulate.R drops these columns; rerun this script afterward.
- The older R scripts (ch04_*.R, mixtures_embeddings.R) and the earlier Python translations (ch04_python.py, mixtures_python.py) still run; their figures (fig4_*.png, fig6_5_bic_by_g.png, fig6_6_embedding.png) are the R versions.
Python: numpy, pandas, scipy, scikit-learn, matplotlib.

## Segments from how customers respond (mixture regression)
- data/ferncastle_discount_test.csv: 12 mailings x 2,000 customers with a randomized discount (0/10/20/30 percent) and two-week spend; data/ferncastle_response_truth.csv: each customer's true response segment (the chapter prints comparisons with it). Simulated with seed 6060.
- python/ch06_mixreg.py: the section's code (pooled regression; the cluster-then-regress error; mixture regression by EM with 10 starts; check against truth; membership model) and Figure 6.7 (figures/fig6_7_discount_response_py.png). The bubble chart is now Figure 6.8. Under a minute.
- mixreg.R: the R translation with flexmix 2.3.19 (stepFlexmix with a concomitant multinomial model).
