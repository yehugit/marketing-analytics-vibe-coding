# Chapter 7 online section: Maps from Text

Surveys are slow and expensive, and they capture only the attributes and brands the researcher chose. Customers, meanwhile, write millions of words about brands in reviews, forums, and social media posts, unprompted and in their own vocabulary. That text can be turned into a map.

Netzer et al. (2012) showed how. They mined consumer posts on online forums in two categories, sedan cars and diabetes drugs, and combined text mining with tools from network analysis to build perceptual maps of each market. They then compared the market structure found in the posts with the structure found in conventional sales and survey data, to assess the validity of the text-based maps and to identify where the two sources disagreed. The basic idea is simple to state. Brands that consumers mention together, and describe with the same words, are seen as similar; counting those co-mentions across many posts produces a similarity matrix, and the multidimensional scaling of the previous sections turns it into a map.

## From Words to Vectors

Counting co-mentions runs into the problem of the switching section: big brands are mentioned with everything. The remedy is the same. Comparing how often two brands are mentioned together with how often their overall mention rates would predict gives a mention index that rewards real association rather than size.

A second route describes each brand by the words customers use about it. The starting point is a **document-term matrix**, with one row per review, one column per word, and each cell counting how often the word appears in the review. Two adjustments make the counts useful. The first is **tf-idf weighting** (term frequency times inverse document frequency): each word's count is multiplied by the logarithm of the number of reviews divided by the number of reviews containing the word (Salton and Buckley 1988). A word that appears in nearly every review, such as "sparkling" or "water," gets a weight near zero, because it says nothing about which brand is being described. The second is length normalization: each review's vector is scaled to length 1, so a long review counts as one opinion, not several.

**Latent semantic analysis** then compresses the weighted matrix (Deerwester et al. 1990). It applies the same singular value decomposition that underlies principal components, after subtracting the average review, and keeps the first few dimensions. Reviews that use related words end up near each other, even if they share few exact words, because the words themselves are placed according to the company they keep. A brand's position on the map is the average position of its reviews.

Modern **embeddings** do the same job with far more power. A neural language model, trained on enormous amounts of text, turns each word, sentence, or review into a list of several hundred numbers, placing texts with similar meanings close together even when they share no words at all: "fizzy" and "bubbly" land near each other without ever appearing in the same review. Chapter 18 works with such models. This chapter uses latent semantic analysis because every step is visible and it runs without downloading a model, and because the question that matters is the same for both: what does closeness on the map actually reflect?

## A Map from Fernhollow's Reviews

Fernhollow collected 1,320 online reviews of the eight brands. Big brands get more of them (420 for Larkspring, 40 for Quenby), and fans of three small brands, Fennoway, Coralith, and Quenby, write longer reviews, about 40 to 45 words against 18 to 22 for the others. About 65 percent of the words in every review are generic category words such as "sparkling," "water," and "bubbles"; the rest are descriptive words, such as "natural," "sugary," "classy," and "bargain," whose frequencies depend on each brand's true position.

> **Prompt**
>
> Build a perceptual map of the eight brands from the review text in reviews.csv using latent semantic analysis, and tell me which brands customers describe alike.

```python
reviews = pd.read_csv("data/reviews.csv")
tokens = reviews.text.str.split().explode()
DTM = pd.crosstab(tokens.index, tokens)                  # reviews x words
U, s, Vt = np.linalg.svd(DTM, full_matrices=False)       # latent semantic analysis
Mraw = pd.DataFrame(U[:, :2] * s[:2]).groupby(reviews.brand.values).mean().loc[brands]
length = DTM.sum(axis=1).groupby(reviews.brand.values).mean().loc[brands]
true_pairs = pdist(truth.loc[brands, ["wholesome", "premium"]])
print("Top words on dimension 1:", " ".join(DTM.columns[np.argsort(-abs(Vt[0]))[:6]]))
print("Correlation of map distances with true distances:",
      round(np.corrcoef(pdist(Mraw), true_pairs)[0, 1], 3))
print("Correlation of brand dimension-1 position with mean review length:",
      round(np.corrcoef(Mraw[0], length)[0, 1], 3))
```

```text
Top words on dimension 1: summer bubbles store sparkling taste fridge
Correlation of map distances with true distances: 0.285
Correlation of brand dimension-1 position with mean review length: -0.998
```

Three more checks: the true distance between Fennoway and Quenby, how common the top words are, and what centering the raw counts does:

```python
U0, s0, _ = np.linalg.svd(DTM - DTM.mean(), full_matrices=False)   # raw counts, centered
Mc = pd.DataFrame(U0[:, :2] * s0[:2]).groupby(reviews.brand.values).mean().loc[brands]
print("True distance, Fennoway to Quenby:", round(true_d.loc["Fennoway", "Quenby"], 2))
print("Share of reviews containing each word:")
print((DTM[["summer", "bubbles", "store", "sparkling"]] > 0).mean().round(2).to_string(header=False))
print("Centered raw counts, map distances vs true distances:",
      round(np.corrcoef(pdist(Mc), true_pairs)[0, 1], 3))
```

```text
True distance, Fennoway to Quenby: 3.14
Share of reviews containing each word:
summer       0.68
bubbles      0.68
store        0.68
sparkling    0.66
Centered raw counts, map distances vs true distances: 0.316
```

> **What Went Wrong**
>
> The assistant reported that Fennoway, Coralith, and Quenby are described alike and sit apart from the rest of the market. In truth Fennoway and Quenby are among the most different pairs of brands, 3.14 units apart on the true map. The words that define the map's first dimension, "summer," "bubbles," "store," and "sparkling," are generic words that appear in about two-thirds of all reviews. Because the code used raw counts, the dimension measured how many words a review contained, and the brand positions on it correlate -0.998 with average review length. The three "similar" brands are simply the brands whose fans write long reviews.
>
> The map's distances correlate only 0.285 with the true distances. Subtracting the average review, a step that sounds like it should help, raises this only to 0.316, because the problem is length and generic words, not the center of the map. A manager who launched a campaign to pull Quenby away from Fennoway would be solving a problem that exists only in the word counts.
>
> The fix is tf-idf weighting, length normalization, and centering before the decomposition.

```python
idf = np.log(len(DTM) / (DTM > 0).sum())                # generic words get weights near zero
TF = DTM * idf
TF = TF.div(np.sqrt((TF ** 2).sum(axis=1)), axis=0)     # each review has length 1
U, s, Vt = np.linalg.svd(TF - TF.mean(), full_matrices=False)   # center, then decompose
Mtf = pd.DataFrame(U[:, :2] * s[:2]).groupby(reviews.brand.values).mean().loc[brands]
survey = PCA(n_components=2).fit_transform(Z.drop(columns="fizz").loc[brands])  # survey map
show = lambda w: "  ".join(f"{x} {idf[x]:.3f}" for x in w)
print("idf of generic words:    ", show(["sparkling", "water", "drink", "taste"]))
print("idf of descriptive words:", show(["natural", "sweet", "luxury", "cheap"]))
print("Top words on dimension 1:", " ".join(TF.columns[np.argsort(-abs(Vt[0]))[:6]]))
print("Top words on dimension 2:", " ".join(TF.columns[np.argsort(-abs(Vt[1]))[:6]]))
print("Correlation of map distances with true distances:",
      round(np.corrcoef(pdist(Mtf), true_pairs)[0, 1], 3))
print("Correlation of text-map distances with survey-map distances:",
      round(np.corrcoef(pdist(Mtf), pdist(survey))[0, 1], 3))
```

```text
idf of generic words:     sparkling 0.418  water 0.391  drink 0.365  taste 0.387
idf of descriptive words: natural 1.087  sweet 1.853  luxury 1.417  cheap 1.554
Top words on dimension 1: bold fun sugary sweet elegant deal
Top words on dimension 2: classy gift luxury elegant healthy refined
Correlation of map distances with true distances: 0.882
Correlation of text-map distances with survey-map distances: 0.856
```

The dimensions are now defined by descriptive words, and the map's distances correlate 0.882 with the truth and 0.856 with the survey map built from attribute ratings earlier in the chapter (Figure 7.7). The axes are tilted relative to the true dimensions: each mixes wholesomeness and premium positioning, with correlations between 0.61 and 0.85 in absolute value. That is no defect, because only distances and directions carry meaning, but it is a reminder to name a text map's axes from the words that define them, not from what the analyst expects.

[Figure 7.7: Maps of the eight brands from raw word counts (left) and from tf-idf weighted, normalized, centered text (right). Generated by positioning/python/ch07_main.py]

The agreement between the two maps is the strongest evidence that either is right. A text map that matches a survey map is probably measuring perceptions. A text map that disagrees calls for the questions of the What Went Wrong box: are the closest brands the ones with similar reviewers, similar review lengths, or similar positions?

Text-based maps have real advantages: they are cheap to update, they can track a market month by month, and they reveal attributes customers care about that no survey asked about. They also inherit the weaknesses of their source. People who post online are not a random sample of buyers, posts about problems outnumber posts about satisfaction, and two brands can be mentioned together because they are rivals or because one is constantly compared unfavorably with the other. Turning text into reliable measures is the subject of Chapter 18; the checks introduced there, above all comparing automated coding with human judgment, apply before any text-based map is trusted.

> **What This Analysis Cannot Tell You**
>
> A perceptual map shows how the people who were surveyed see the brands that were included, on the attributes that were asked about, at the time of the survey. Each part of that sentence is a limit. Nonbuyers of the category, brands left off the list, and attributes nobody thought to ask about are invisible. Perceptions also change, sometimes because a competitor is advertising to change them.
>
> A map of perceptions does not show what drives choice. That requires the preference layer, and even preference ratings are stated, not revealed in purchases; Chapters 3 and 10 show how choice data address this.
>
> Above all, an empty region of a map is not a market opportunity. Space is empty either because no firm has noticed it or because nobody wants a brand there, and the map alone cannot tell which. A position is an opportunity only if a large enough group of customers has its ideal point nearby, the firm can make customers believe it belongs there, and competitors cannot easily follow. The map can support that argument; it cannot make it.
