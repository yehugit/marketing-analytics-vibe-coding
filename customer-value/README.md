# Chapter 9: What Is a Customer Worth?

Run every script from this folder (the chapter folder); all paths are relative to it (data/..., figures/...).

| Script | What it does |
| --- | --- |
| python/ch09_main.py | The chapter's main code in Python (the chapter is Python first): every block shown in the chapter, in reading order, plus the numbers quoted in the text, Figures 9.1-9.3 (figures/fig9_*_py.png) and the exercise checks. Run as python3 python/ch09_main.py |
| ch09_translation.R | Same Analysis in R: club lifetime value, BG/NBD fit and holdout prediction, repaired churn model (base R, no packages) |
| ch07_basics.R | Present value conventions, the closed form, and the two-club switching model |
| ch07_club.R | Book club lifetime value: dashboard rate, retention by tenure, sensitivity grid, bootstrap; Figure 9.1 |
| ch07_shop.R | BG/NBD model fitted by maximum likelihood, holdout check, P(alive), base value; Figure 9.3 |
| ch07_translation.py | Python library versions (numpy-financial, lifetimes) for the library-default column of Table 9.3 |
| churn_simulate.R | Simulates the churn snapshots for 2024, 2025 (with the randomized $20 credit test) and 2026 (seed 9091); writes data/ |
| churn_model.R | Leaky and clean churn models, out-of-time accuracy, estimates against the truth |
| retention_targeting.R | Member-level lifetime values, the uplift model, and the comparison of targeting rules; Figure 9.2 |
| churn_translation.py | Python churn model with scikit-learn: penalty default and the predict_proba column (Table 9.3) |

Python needs: pandas, numpy, scipy, statsmodels, scikit-learn, matplotlib; the library comparison also needs numpy-financial and lifetimes.
The R scripts (ch07_*.R, churn_*.R, retention_targeting.R) are the earlier R main code; they still run and give the same results, except the bootstrap, whose draws differ between R (set.seed(7072)) and Python (numpy default_rng(7072)), and the leaky churn model, which does not converge in either language (as-deployed AUC 0.614 in R, 0.613 in Python).
The worked-example truth (true parameters and who was still active at week 78) is in data/; it is stated in the chapter.

Run the churn scripts in order: churn_simulate.R, churn_model.R, retention_targeting.R, churn_translation.py. The churn truth (coefficients and offer effects) is in data/churn_truth.csv and is stated in the chapter.
