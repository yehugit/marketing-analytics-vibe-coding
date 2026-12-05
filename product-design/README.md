# Chapter 10: What Should We Build? (product design and new products)

The chapter is Python first. Run everything from this folder (the chapter folder); all paths are relative to it (data/..., figures/...):
- python/ch10_main.py: the chapter's main analysis (pooled conditional logit by maximum likelihood with scipy; attribute importance; the price-label base-level error; two-class latent class logit by EM, about a minute; market simulators; Table 10.3; Marlowe Kitchen pretest forecast, Table 10.4; Figure 10.4 as figures/fig10_2_duplicate_py.png, the image used in the chapter; it was Figure 10.2 before the hierarchical Bayes section was added). Blocks marked "#### doc block" are the code shown in the chapter, in order.
- python/ch10_hb.py: the section "Part-Worths for Every Rider": hierarchical Bayes logit with PyMC (4 chains x 2,000 draws, seed 1, about 4 minutes on 4 cores; tested with pymc 6.4.0, arviz 1.3.0); the averaged-ratio willingness-to-pay error; rider-level recovery against data/true_individual.csv; Figure 10.3 as figures/fig10_2_hb_wtp.png (Figure 10.2 is a diagram in the doc).
- hb.R: the hierarchical Bayes part of "Same Analysis in R" (bayesm 3.1.6, rhierMnlRwMixture; default prior and prior spread scaled to 0.1; about 1.5 minutes).
- translate_r.R: the "Same Analysis in R" section (faithful optim translation, binary-logit shortcut, factor base level).

Earlier R scripts (still run; they produced the chapter's numbers before the Python conversion):
- sim_cbc.R: simulates Halverton Cycles' choice-based conjoint study (data/cbc_choices.csv, true part-worths). Do not rerun unless the data are to be regenerated.
- mnl.R: pooled conditional logit by maximum likelihood (optim); willingness to pay; the price-label base-level error; attribute importance.
- latent_class_sim.R: two-class latent class logit by EM (takes a few minutes); market simulators (pooled, latent class, true).
- fig_duplicate.R: the R version of Figure 10.2 (figures/fig10_1_duplicate.png).
- pretest.R: Marlowe Kitchen trial-repeat forecast; simulates data/past_launches.csv and data/concept_test.csv.
- data_structure_check.R: the resp-and-task check and the task-column-alone error.
- translate.py: the earlier Python translation (scipy conditional logit, scikit-learn binary shortcut, pandas dummies).

All data are simulated. No random step in the analysis: the EM starts from fixed values and every estimate is deterministic, so no split or fold columns were needed.
