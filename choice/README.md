# Chapter 3: How Do Customers Choose? (folder: choice)

Run every script from inside this folder. The chapter is Python first: the main analysis is `python/ch03_main.py`; the R scripts below are the translation and the original drafts.

0. `python3 python/ch03_main.py` runs the whole chapter in Python (decision rules, logit models, Table 3.3 and the awareness counterfactual, elasticities, clone, loyalty, switching, purchase counts, reach, Figure 3.2 as `figures/fig3_2_purchase_counts_py.png` (the image in the chapter)).

1. `Rscript 01_decision_rules.R` applies compensatory and noncompensatory rules to five products.
2. `Rscript 02b_choice_data_layout.R` the choice-data layout (one row per brand per occasion) and the counts-from-purchases check.
3. `Rscript 04_purchase_counts.R` Poisson versus negative binomial purchase counts, four-week reach, and the original R version of Figure 3.2 (`figures/fig3_1_purchase_counts.png`, no longer in the chapter).
4. `Rscript translate_choice.R` R translation for the section "Same Analysis in R" (elimination by aspects with and without the single-survivor sampling trap, page-view logit, last-purchase model with and without grouping, glm.nb theta, dnbinom reach). `translate_choice.py` is the superseded Python translation from the R-first draft.

Data note: the awareness counterfactual's 750 households were drawn once in R (set.seed(3103)) and stored as `awareness_campaign` in `data/households.csv` so both languages use the same households.

`choice_helpers.R` holds the shared logit fitter (maximum likelihood with optim and an analytic gradient). The standard R package for these models is mlogit, which could not be installed where the book was drafted; the hand-coded fitter gives the same estimates for a conditional logit.
