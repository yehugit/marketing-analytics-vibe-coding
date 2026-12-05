# Chapter 18: the same analyses in Python. Run from inside the text/ folder.
import re
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import NMF, TruncatedSVD
from sklearn.metrics import cohen_kappa_score

reviews = pd.read_csv("data/reviews.csv")
truth = pd.read_csv("data/reviews_truth.csv")
d = reviews.merge(truth, on="review_id")
bing = pd.read_csv("data/bing.csv")
lex = dict(zip(bing["word"], np.where(bing["sentiment"] == "positive", 1, -1)))
negators = {"not", "no", "never", "nothing", "can't", "cannot", "don't", "doesn't",
            "didn't", "isn't", "wasn't", "won't", "wouldn't", "without"}

def score(tokens, negation):
    s = 0
    for i, w in enumerate(tokens):
        if w in lex:
            v = lex[w]
            if negation and any(t in negators for t in tokens[max(0, i - 3):i]):
                v = -v
            s += v
    return s

def shares(analyzer, negation):
    sc = d["text"].apply(lambda t: score(analyzer(t), negation))
    return (sc > 0).groupby(d["product"]).mean().round(3)

# 1. the translation an assistant typically writes: CountVectorizer with
#    English stop words removed, then the negation rule
default = CountVectorizer(stop_words="english").build_analyzer()
print("Tokens for 'Can't fault it. Not bad at all.':", default("Can't fault it. Not bad at all."))
print("Naive, default tokenizer:\n", shares(default, False))
print("Negation rule, default tokenizer:\n", shares(default, True))
# 2. a tokenizer that keeps apostrophes and stop words
keep = CountVectorizer(token_pattern=r"[a-z]+(?:'[a-z]+)?", lowercase=True).build_analyzer()
print("Negation rule, apostrophes and stop words kept:\n", shares(keep, True))
print("Truth:\n", (d["true_sentiment"] == "Positive").groupby(d["product"]).mean().round(3))

# 3. topics with scikit-learn's NMF, five components, default initialization
tf = TfidfVectorizer(stop_words="english", min_df=5)
X = tf.fit_transform(d["text"])
vocab = np.array(tf.get_feature_names_out())
nmf = NMF(n_components=5, random_state=1, max_iter=500)
W = nmf.fit_transform(X)
assign = W.argmax(axis=1)
for j, h in enumerate(nmf.components_):
    print(f"Python topic {j + 1}:", ", ".join(vocab[np.argsort(-h)[:7]]))
ct = pd.crosstab(assign + 1, d["true_topic"])
print(ct)
print("Purity:", round(ct.max(axis=1).sum() / ct.values.sum(), 3))

# 4. latent semantic analysis with TruncatedSVD
svd = TruncatedSVD(n_components=50, random_state=1)
svd.fit(X)
wv = svd.components_.T * svd.singular_values_
def nearest(w, n=6):
    i = list(vocab).index(w); v = wv[i]
    sims = wv @ v / (np.linalg.norm(wv, axis=1) * np.linalg.norm(v) + 1e-12)
    order = [j for j in np.argsort(-sims) if j != i][:n]
    return ", ".join(f"{vocab[j]} ({sims[j]:.2f})" for j in order)
print("Nearest to motor:", nearest("motor"))

# 5. kappa on the fresh validation sample
v = pd.read_csv("data/human_validation.csv").merge(pd.read_csv("data/assistant_codes.csv"), on="review_id")
print("Kappa, assistant vs reconciled human codes:", round(cohen_kappa_score(v["assistant_theme"], v["reference"]), 3))
print("Kappa, coder 1 vs coder 2:", round(cohen_kappa_score(v["coder1"], v["coder2"]), 3))
