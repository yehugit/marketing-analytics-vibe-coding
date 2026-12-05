# Chapter 18: What Are Customers Saying? Main analysis in Python.
# Each block below is the code shown in the chapter, in order. The blocks
# marked "check" print numbers quoted in the prose or tables; the figure
# blocks write Figures 18.1 and 18.4 to figures/.
# Run from the chapter folder (text/): python python/ch18_main.py
import warnings
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore", category=FutureWarning)

def block(title):
    print("\n" + "=" * 70 + "\n" + title + "\n" + "=" * 70)

# ---- Block 1: three example reviews ----
block("Block 1: three reviews")
import re
import textwrap
import numpy as np
import pandas as pd
from sklearn.decomposition import NMF

reviews = pd.read_csv("data/reviews.csv")
ex = reviews[reviews["review_id"].isin(["R00005", "R01200", "R02400"])]
for _, r in ex.iterrows():
    print(textwrap.fill(f"{r['review_id']} {r['product']} {r['stars']} stars: {r['text']}",
                        width=78, subsequent_indent="  "))

# ---- Block 2: naive dictionary sentiment ----
block("Block 2: naive dictionary sentiment")
bing = pd.read_csv("data/bing.csv")
lex = dict(zip(bing["word"], np.where(bing["sentiment"] == "positive", 1, -1)))

def words(text):
    # lowercase words; apostrophes inside a word are kept, so "can't" stays whole
    return re.findall(r"[a-z0-9]+(?:'[a-z0-9]+)*", text.lower())

reviews["tokens"] = reviews["text"].apply(words)
reviews["score"] = reviews["tokens"].apply(lambda ws: sum(lex.get(w, 0) for w in ws))
print(reviews.groupby("product")["score"].agg(
    share_positive=lambda s: round((s > 0).mean(), 3),
    mean_score=lambda s: round(s.mean(), 3)))

# ---- Block 3: stars by product ----
block("Block 3: stars by product")
print(reviews.groupby("product")["stars"].agg(n="size", stars=lambda s: round(s.mean(), 2)))

# ---- Block 3b: true sentiment by product (What Went Wrong box) ----
block("Block 3b: true sentiment by product")
truth = pd.read_csv("data/reviews_truth.csv")
d = reviews.merge(truth, on="review_id")
print((d["true_sentiment"] == "Positive").groupby(d["product"]).mean().round(3).to_frame("share_favorable"))

# ---- Block 4: negation-aware score and accuracy ----
block("Block 4: negation rule")
negators = {"not", "no", "never", "nothing", "can't", "cannot", "don't",
            "doesn't", "didn't", "isn't", "wasn't", "won't", "wouldn't", "without"}

def score_negation(ws):
    # a sentiment word counts with its sign reversed if a negator sits
    # one to three words before it in the same review
    total = 0
    for i, w in enumerate(ws):
        if w in lex:
            flipped = any(t in negators for t in ws[max(0, i - 3):i])
            total += -lex[w] if flipped else lex[w]
    return total

reviews["score2"] = reviews["tokens"].apply(score_negation)
print("Negation-aware dictionary: share scored positive")
print((reviews["score2"] > 0).groupby(reviews["product"]).mean().round(3).to_frame("share_positive"))

truth = pd.read_csv("data/reviews_truth.csv")
d = reviews.merge(truth, on="review_id")
pos = d["true_sentiment"] == "Positive"
print(f"Accuracy against true sentiment:  naive {((d['score'] > 0) == pos).mean():.3f}"
      f"   negation-aware {((d['score2'] > 0) == pos).mean():.3f}")

# ---- Figure 18.1: share scored positive, three ways ----
f1 = pd.DataFrame({"Word count, no negation": (d["score"] > 0).groupby(d["product"]).mean(),
                   "Negation-aware": (d["score2"] > 0).groupby(d["product"]).mean(),
                   "True sentiment": pos.groupby(d["product"]).mean()})
plt.rcParams.update({"font.size": 15})
fig, ax = plt.subplots(figsize=(8, 4.5))
xpos = np.arange(3)
for i, (prod, grey) in enumerate([("Ember", "0.35"), ("Gale", "0.75")]):
    ax.bar(xpos + (i - 0.5) * 0.38, f1.loc[prod], width=0.38, color=grey, label=prod)
ax.set_xticks(xpos, f1.columns)
ax.set_ylabel("Share of reviews positive")
ax.set_ylim(0, 0.85)
ax.grid(axis="y", color="0.9")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig18_1_sentiment_py.png", dpi=200, facecolor="white")
plt.close(fig)

block("Check: truth, sarcasm, frozen, stop-word negators, tokens")
print("True share positive:\n", pos.groupby(d["product"]).mean().round(3))
sar = d[d["sarcastic"] == 1]
print("Sarcastic reviews:", len(sar), " negation-aware correct:",
      round(((sar["score2"] > 0) == (sar["true_sentiment"] == "Positive")).mean(), 3))
fr = d[d["tokens"].apply(lambda ws: "frozen" in ws)]
print("Reviews containing 'frozen':", len(fr), " share favorable:",
      round((fr["true_sentiment"] == "Positive").mean(), 3), " lexicon tag:", lex.get("frozen"))
stop = set(pd.read_csv("data/stop_words.csv")["word"])
print("Negators on the stop word list:", sorted(negators & stop), len(negators & stop))
print("Tokens:", reviews["tokens"].str.len().sum(), " median per review:",
      reviews["tokens"].str.len().median())

# ---- Block 5: document-term matrix ----
block("Block 5: document-term matrix")
stop = set(pd.read_csv("data/stop_words.csv")["word"])
tok = reviews[["review_id", "tokens"]].explode("tokens", ignore_index=True).dropna()
tok = tok.rename(columns={"tokens": "word"})
tok = tok[~tok["word"].isin(stop)]                   # fine for topics, not for sentiment
tok = tok[~tok["word"].str.fullmatch(r"[0-9]+")]     # drop numbers
n_reviews = tok.groupby("word")["review_id"].nunique()
tok = tok[tok["word"].isin(n_reviews[n_reviews >= 5].index)]   # words in 5+ reviews
# one row per review, one column per word
dtm = pd.crosstab(tok["review_id"], tok["word"]).reindex(sorted(reviews["review_id"]), fill_value=0)
print(f"Document-term matrix: {dtm.shape[0]} reviews x {dtm.shape[1]} words; "
      f"{100 * (dtm.values > 0).mean():.1f} percent of cells nonzero")

block("Check: stop words removed before scoring (Table 18.5)")
no_stop = reviews["tokens"].apply(lambda ws: [w for w in ws if w not in stop])
plain_ns = no_stop.apply(lambda ws: sum(lex.get(w, 0) for w in ws))
neg_ns = no_stop.apply(score_negation)
print(pd.DataFrame({"plain": (plain_ns > 0).groupby(reviews["product"]).mean().round(3),
                    "negation": (neg_ns > 0).groupby(reviews["product"]).mean().round(3)}))
print("Lexicon words on the stop list that occur in reviews:",
      sorted({w for ws in reviews["tokens"] for w in ws if w in lex and w in stop}))

block("Check: scikit-learn default tokenizer and stop list (Exercise 4)")
from sklearn.feature_extraction.text import CountVectorizer
default = CountVectorizer(stop_words="english").build_analyzer()
print(default("Can't fault it. Not bad at all."))
dflt = reviews["text"].apply(default)
print(pd.DataFrame({"plain": (dflt.apply(lambda ws: sum(lex.get(w, 0) for w in ws)) > 0)
                    .groupby(reviews["product"]).mean().round(3),
                    "negation": (dflt.apply(score_negation) > 0).groupby(reviews["product"]).mean().round(3)}))

block("Check: One Review, Three Shapes")
allw = reviews[["review_id", "product", "stars", "tokens"]].explode("tokens", ignore_index=True).dropna()
print("Rows after tokenizing:", len(allw), " R01200 rows:", (allw["review_id"] == "R01200").sum())
print(allw[allw["review_id"] == "R01200"].head(6)[["review_id", "stars", "tokens"]].to_string(index=False))
per_review = reviews.groupby("product")["stars"].mean().round(2)
per_word = allw.groupby("product")["stars"].mean().round(2)
print(pd.DataFrame({"per_review": per_review, "per_word": per_word}))
print("Median words per review by stars:\n", reviews.groupby("stars")["tokens"].apply(lambda s: s.str.len().median()))
print("Distinct words:", allw["tokens"].nunique(),
      " after stop words:", allw.loc[~allw["tokens"].isin(stop), "tokens"].nunique(),
      " in 5+ reviews:", dtm.shape[1])
row = dtm.loc["R01200"]
print("R01200 nonzero cells:", row[row > 0].to_dict())
kept = (dtm > 0).sum(axis=1)
print("Reviews keeping three words or fewer:", (kept <= 3).sum())

# ---- Block 6: tf-idf and five topics ----
block("Block 6: tf-idf and five topics")
# tf-idf: weight each count by how rare the word is, then scale each review to length 1
X = dtm.to_numpy(dtype=float)
idf = np.log(X.shape[0] / (X > 0).sum(axis=0))
tfidf = X * idf
tfidf = tfidf / np.maximum(np.sqrt((tfidf ** 2).sum(axis=1, keepdims=True)), 1e-12)
vocab = dtm.columns.to_numpy()

# nonnegative matrix factorization from a random start with a fixed seed
nmf5 = NMF(n_components=5, init="random", random_state=4, max_iter=1000)
W = nmf5.fit_transform(tfidf)          # W: reviews x 5; nmf5.components_: 5 x words
assign5 = W.argmax(axis=1) + 1         # each review's main topic
for j, h in enumerate(nmf5.components_, start=1):
    print(f"Topic {j}:", ", ".join(vocab[np.argsort(-h)[:7]]))

topics = reviews.set_index("review_id").loc[dtm.index].assign(topic=assign5)
gale = topics[topics["product"] == "Gale"]
period = np.where(pd.to_datetime(gale["date"]) >= "2026-03-01", "after", "before")
print("\nGale: share of reviews by topic")
print(pd.crosstab(period, gale["topic"], normalize="index").round(3)
      .reindex(["before", "after"]).rename_axis(index=None, columns=None))

# ---- Block 6b: Table 18.2 and true Gale shares (What Went Wrong box) ----
block("Block 6b: Table 18.2 and true Gale shares")
order = ["performance", "noise", "cleaning", "durability", "price", "delivery"]
true_topic = truth.set_index("review_id").loc[dtm.index, "true_topic"]
print(pd.crosstab(assign5, true_topic.to_numpy()).reindex(columns=order, fill_value=0)
      .rename_axis(index="topic", columns=None))
print("\nGale: true share of reviews by topic")
print(pd.crosstab(period, true_topic.loc[gale.index].to_numpy(), normalize="index").round(3)
      .reindex(index=["before", "after"], columns=order).rename_axis(index=None, columns=None))

block("Check: Table 18.2, purity, true Gale shares, six topics")
true_topic = truth.set_index("review_id").loc[dtm.index, "true_topic"].to_numpy()
tab = pd.crosstab(assign5, true_topic)
print(tab)
print("Purity, five topics:", round(tab.max(axis=1).sum() / tab.values.sum(), 3))
gt = truth.set_index("review_id").loc[gale.index, "true_topic"]
print(pd.crosstab(period, gt.to_numpy(), normalize="index").round(3))
for s in [1, 2, 3]:
    f = NMF(n_components=6, init="random", random_state=s, max_iter=1000)
    a = f.fit_transform(tfidf).argmax(axis=1) + 1
    tt = pd.crosstab(a, true_topic)
    print(f"\nk = 6, seed {s}: purity {tt.max(axis=1).sum() / tt.values.sum():.3f}, "
          f"error {f.reconstruction_err_:.2f}")
    for j, h in enumerate(f.components_, start=1):
        print(f"  Topic {j}:", ", ".join(vocab[np.argsort(-h)[:7]]))
    print(tt)
    sent = truth.set_index("review_id").loc[dtm.index, "true_sentiment"].to_numpy()
    print(pd.crosstab(a, sent))

# ---- Block 7: latent semantic analysis ----
block("Block 7: latent semantic analysis")
U, sv, Vt = np.linalg.svd(tfidf, full_matrices=False)
wv = Vt[:50].T * sv[:50]                  # one row per word

def nearest(w, n=5):
    v = wv[vocab == w][0]
    sims = wv @ v / (np.linalg.norm(wv, axis=1) * np.linalg.norm(v))
    order = [j for j in np.argsort(-sims) if vocab[j] != w][:n]
    return ", ".join(f"{vocab[j]} ({sims[j]:.2f})" for j in order)

for w in ["died", "cracked", "motor"]:
    print(f"Nearest to {w:<8} {nearest(w)}")

block("Check: variation kept and search by meaning")
print("Share of variation kept by 50 dimensions:", round((sv[:50] ** 2).sum() / (sv ** 2).sum(), 3))
dv = U[:, :50] * sv[:50]
qv = wv[np.isin(vocab, ["motor", "died", "smoke"])].sum(axis=0)
sims = dv @ qv / (np.linalg.norm(dv, axis=1) * np.linalg.norm(qv) + 1e-12)
top = dtm.index[np.argsort(-sims, kind="stable")[:200]]
print(truth.set_index("review_id").loc[top, "true_topic"].value_counts())
txt = reviews.set_index("review_id").loc[top, "text"]
print("Contain neither 'died' nor 'smoke':", (~txt.str.contains("died|smoke")).sum())

# ---- Block 8: kappa ----
block("Block 8: kappa")
v = pd.read_csv("data/human_validation.csv")
codes = pd.read_csv("data/assistant_codes.csv")

def kappa(a, b):
    a, b = a.reset_index(drop=True), b.reset_index(drop=True)
    po = (a == b).mean()                                                          # observed agreement
    pe = (a.value_counts(normalize=True) * b.value_counts(normalize=True)).sum()  # chance agreement
    return po, pe, (po - pe) / (1 - pe)

va = v.merge(codes, on="review_id")
k1 = kappa(va["coder1"], va["coder2"])
k2 = kappa(va["assistant_theme"], va["reference"])
print("Human coder 1 vs coder 2:         agreement %.3f, chance %.3f, kappa %.3f" % k1)
print("Assistant vs reconciled codes:    agreement %.3f, chance %.3f, kappa %.3f" % k2)

# ---- Block 9: like-for-like agreement (pending suggestion) ----
block("Block 9: like-for-like agreement")
pairs = {"Assistant vs coder 1:": ("assistant_theme", "coder1"),
         "Assistant vs coder 2:": ("assistant_theme", "coder2"),
         "Coder 1 vs reconciled codes:": ("coder1", "reference"),
         "Coder 2 vs reconciled codes:": ("coder2", "reference")}
for label, (a, b) in pairs.items():
    print("%-33sagreement %.3f, chance %.3f, kappa %.3f" % ((label,) + kappa(va[a], va[b])))

# ---- Block 9b: Table 18.4 confusion matrix ----
block("Block 9b: Table 18.4")
print(pd.crosstab(va["reference"], va["assistant_theme"]).reindex(index=order, columns=order, fill_value=0)
      .rename_axis(index=None, columns=None))

# ---- Block 9c: prompt examples (What Went Wrong box) ----
block("Block 9c: prompt examples")
pe = codes[codes["prompt_example"] == 1].merge(truth, on="review_id")
print("Assistant vs true topics, 40 prompt examples: agreement %.3f, chance %.3f, kappa %.3f"
      % kappa(pe["assistant_theme"], pe["true_topic"]))

block("Check: Table 18.4, prompt examples, precision, counts")
themes = ["performance", "noise", "cleaning", "durability", "price", "delivery"]
print(pd.crosstab(va["reference"], va["assistant_theme"]).reindex(index=themes, columns=themes, fill_value=0))
pe_rows = codes[codes["prompt_example"] == 1].merge(truth, on="review_id")
print("Prompt examples:", len(pe_rows), " kappa %.3f" % kappa(pe_rows["assistant_theme"], pe_rows["true_topic"])[2])
dur = va[va["assistant_theme"] == "durability"]
print("Precision of durability code:", round((dur["reference"] == "durability").mean(), 3))
full = codes.merge(truth, on="review_id")
print(pd.DataFrame({"assistant": full["assistant_theme"].value_counts(),
                    "truth": full["true_topic"].value_counts()}).reindex(themes))

# ---- Block 10: ratings versus all buyers ----
block("Block 10: ratings versus all buyers")
buyers = pd.read_csv("data/buyers.csv")
pct = pd.DataFrame({"all_buyers": buyers["satisfaction"].value_counts(normalize=True),
                    "reviews": reviews["stars"].value_counts(normalize=True)}).sort_index().T
print("Percent at each level")
print((100 * pct).round(1))

block("Check: review rate")
print(len(reviews), len(buyers), round(len(reviews) / len(buyers), 3))

# ---- Block 11: themes, stars, and the supplier change ----
block("Block 11: codes to decisions")
d = reviews.merge(codes, on="review_id")
d["after"] = pd.to_datetime(d["date"]) >= "2026-03-01"
print("Gale reviews by theme")
print(d[d["product"] == "Gale"].groupby("assistant_theme")["stars"].agg(
    n="size", low=lambda s: round((s <= 2).mean(), 2), stars=lambda s: round(s.mean(), 2))
    .sort_values("stars"))
print("\nShare of reviews coded durability, before March 2026 and from March 2026")
share = (d["assistant_theme"] == "durability").groupby([d["product"], d["after"]]).mean()
print(share.unstack().round(3).rename(columns={False: "before", True: "from_march"})
      .rename_axis(columns=None))

# ---- Figure 18.4: monthly share coded durability ----
m = d.assign(month=pd.to_datetime(d["date"]).dt.to_period("M").dt.to_timestamp())
m = (m["assistant_theme"] == "durability").groupby([m["product"], m["month"]]).mean()
fig, ax = plt.subplots(figsize=(8, 4.5))
for prod, style in [("Ember", "-"), ("Gale", "--")]:
    ax.plot(m[prod].index, m[prod].values, style, color="black", linewidth=2, label=prod)
ax.axvline(pd.Timestamp("2026-03-01"), linestyle=":", color="black")
ticks = pd.to_datetime(["2025-01-01", "2025-07-01", "2026-01-01", "2026-07-01"])
ax.set_xticks(ticks, [t.strftime("%b %Y") for t in ticks])
ax.set_ylabel("Share coded durability")
ax.grid(axis="y", color="0.9")
ax.legend(frameon=False, loc="upper left")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig("figures/fig18_4_durability_trend_py.png", dpi=200, facecolor="white")
plt.close(fig)

block("Check: true durability shares")
dt = d.merge(truth, on="review_id")
print((dt["true_topic"] == "durability").groupby([dt["product"], dt["after"]]).mean().round(3))

# ---- Block 12: quotes ----
block("Block 12: quotes")
q = reviews[reviews["review_id"].isin(["R02005", "R02341"])]
for _, r in q.iterrows():
    month = pd.to_datetime(r["date"]).strftime("%B %Y")
    unit = "star" if r["stars"] == 1 else "stars"
    print(f"{r['review_id']} ({month}, {r['stars']} {unit}): \"{r['text']}\"")
