# Chapter 18: What Are Customers Saying? (text as data)

The chapter's main code is Python: python/ch18_main.py runs every block shown in the chapter, in order, plus "check" blocks that print the numbers quoted in the prose and tables, and writes Figures 18.1 and 18.4 (figures/fig18_1_sentiment_py.png, figures/fig18_4_durability_trend_py.png; these are the images in the chapter). Run it from this folder: `python python/ch18_main.py`.

The "Same Analysis in R" section is translate.R: run from inside this folder, `Rscript translate.R`.

The five-topic factorization uses scikit-learn's NMF with init="random" and random_state=4. Seeds 2, 4 and 5 merge the noise and durability reviews into one topic (the planted error of the topics section); seeds 1 and 3 merge durability with delivery instead.

Data (data/):
- reviews.csv, reviews_truth.csv, buyers.csv: simulated once (the simulation script is not part of these files). The chapter's code reads reviews_truth.csv because the worked examples state the truth.
- assistant_codes.csv, human_validation.csv: SIMULATED assistant and human theme codes (coders.R).
- bing.csv: the Bing opinion lexicon (Hu and Liu 2004) as distributed with R's tidytext package.
- stop_words.csv: tidytext's stop word list (1,149 rows), saved so that Python and R use the same list.

Older R scripts (the chapter's main code before it became Python first; still run and give the same numbers):
sentiment.R, fig18_1_sentiment.R, topics.R, lsa.R, coders.R, ratings.R, decisions.R, structure.R.
fig18_1_sentiment.R and decisions.R write the ggplot versions of the two figures (figures/fig18_1_sentiment.png, figures/fig18_2_durability_trend.png); the chapter no longer uses them.
Note: topics.R uses R's hand-coded multiplicative updates with set.seed(1), so its five topics match the R translation, not the Python main code.

translate.py is the old Python translation (scikit-learn defaults); it is superseded by python/ch18_main.py and kept only for comparison.
embeddings_optional.py: modern sentence embeddings (needs a pretrained model download; not run when the book was written).

Python: pandas, numpy, scikit-learn, matplotlib. R packages: dplyr, tidyr, tidytext, ggplot2.
