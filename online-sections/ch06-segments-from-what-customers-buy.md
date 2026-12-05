# Chapter 6 online section: Segments from What Customers Buy

The fields clustered so far were chosen by someone: total spending, order counts, shares of three product groups. A firm with transaction records can skip that choice and segment on the purchases themselves. Ferncastle's purchase file for the year has one row for each customer and product bought, which reshapes into a matrix of 2,000 customers by 60 products. Most cells are empty: 71 percent of customer-product pairs show no purchase, and the median customer bought 27 units.

The reshaping is the step to understand before asking for it. Each row of the purchase file is one customer and one product, and the matrix has one row per customer and one column per product:

| customer_id | product | units |
|---|---|---|
| C0001 | Gaiters | 1 |
| C0001 | Gift card | 1 |
| C0001 | Candle | 1 |
| C1591 | Running vest | 3 |
| C1591 | Hand warmers | 2 |

↓ *Spread products across the columns: one row per customer, 60 product columns*

| customer_id | Running vest | Gaiters | Gift card | Candle | Hand warmers | ... |
|---|---|---|---|---|---|---|
| C0001 | 0 | 1 | 1 | 1 | 1 | ... |
| C1591 | 3 | 0 | 0 | 0 | 2 | ... |

A product a customer never bought appears as 0, not as missing: the absence of a purchase is information about the customer. The 34,231 rows of the purchase file become a matrix of 2,000 rows and 60 columns.

Sixty sparse columns are too many to cluster directly, and most of their variation is noise. An **embedding** compresses them. A low-rank factorization represents each customer and each product by a few coordinates, chosen so that customers who buy similar things end up close together and products bought by similar customers end up close together. The same idea underlies the recommenders of Chapter 8 and the word embeddings of Chapter 18. The simplest version is the singular value decomposition, a close relative of the principal components of Chapter 7. It rewrites the customer-by-product table as a few underlying buying patterns, ranked from the one that accounts for the most of the table to the one that accounts for the least. Each customer gets a score on each pattern, and keeping only the first few patterns keeps the main differences in what customers buy while dropping most of the noise.

> **Prompt**
>
> Build a customer-by-product matrix of units from ferncastle_purchases.csv. Reduce it to three dimensions with a singular value decomposition and cluster the customers' coordinates into four segments with k-means. Then name each segment from the products it buys.

The assistant's first version took the logarithm of each count, centered each product's column, and decomposed the result. A check of what the first dimension measures shows the problem: customers' scores on it correlate at -0.95 with the total number of units they bought. The leading dimension describes how much a customer buys, not what. Clusters built on it are mostly volume tiers, the same mistake as Ferncastle's spending tiers at the start of the chapter, and they match the true segments with an adjusted Rand index of only 0.335.

The revision removes what volume and popularity alone would predict before looking for structure. Each cell is compared with the count expected if every customer spread purchases across products in proportion to the products' overall popularity; the scaled difference is what the decomposition sees. This is the arithmetic of correspondence analysis, a mapping method related to those in Chapter 7.

```python
purchases = pd.read_csv("data/ferncastle_purchases.csv").merge(
    pd.read_csv("data/ferncastle_products.csv"), on="product_id")
M = purchases.pivot_table(index="customer_id", columns="product_name",
                          values="units", aggfunc="sum", fill_value=0)
P = M.to_numpy() / M.to_numpy().sum()            # M: 2,000 x 60 table of units
expected = np.outer(P.sum(axis=1), P.sum(axis=0))
S = (P - expected) / np.sqrt(expected)
U, d, Vt = np.linalg.svd(S, full_matrices=False)
emb = U[:, :3] * d[:3]                           # three coordinates per customer
km_emb = KMeans(n_clusters=4, n_init=25, random_state=0).fit(emb)
print("Share of variation in first 6 dimensions:", (d[:6] ** 2 / (d ** 2).sum()).round(3))
print("Correlation of dimension 1 scores with total units bought:",
      round(np.corrcoef(U[:, 0], M.sum(axis=1))[0, 1], 3))
print("ARI, k-means on the 3-dimension residual embedding vs truth:",
      round(adjusted_rand_score(truth["true_segment"], km_emb.labels_), 3))
```

```text
Share of variation in first 6 dimensions: [0.089 0.072 0.054 0.019 0.018 0.018]
Correlation of dimension 1 scores with total units bought: -0.029
ARI, k-means on the 3-dimension residual embedding vs truth: 0.9
```

Three dimensions stand clear of the rest, which is what four segments would produce, and the first dimension no longer tracks volume. Clustering the three coordinates recovers the true segments with an adjusted Rand index of 0.900, without anyone choosing which fields describe a customer. Adding a fourth, fifth, or sixth dimension changes the result by 0.002 or less.

[image: Figure 6.6]

[Figure 6.6: Customers plotted on the first two embedding dimensions, marked by their k-means segment. Generated by segmentation/python/ch06_figures_py.py]

The dimensions themselves have no names. The products at the two ends of the first dimension are candles, gift cards, picture books, and holiday ornaments at one end and GPS watches, road shoes, running vests, and carabiner sets at the other, a contrast between gift shoppers and everyone else. A refit can reverse a dimension's direction or rotate several dimensions into one another, so "dimension 2" means nothing outside one particular run. Segments are easier to name than dimensions, but only with care. Asked to name each segment from its products, the assistant first listed each segment's four best sellers:

```python
cl = km_emb.labels_
units_by = M.groupby(cl).sum()                   # units by segment and product
for k in units_by.index:
    top_units = units_by.loc[k].sort_values(ascending=False).index[:4]
    print(f"Cluster {k} (n={(cl == k).sum()})  top units: {', '.join(top_units)}")
```

```text
Cluster 0 (n=358)  top units: Hand warmers, Bandana, Bug spray, Carabiner set
Cluster 1 (n=540)  top units: Hand warmers, Bandana, Candle, Bug spray
Cluster 2 (n=653)  top units: Hand warmers, Bandana, Bug spray, Batteries
Cluster 3 (n=449)  top units: Hand warmers, Bandana, Bug spray, Batteries
```

Every segment's best sellers are the same everyday basics, because everyone buys them. Names drawn from this list would call every segment "basics buyers." The useful measure is **lift**: a product's share of the segment's units divided by its share of all units. A lift of 3 means the segment buys the product three times as heavily as the average customer. Ranked by lift, with a minimum of 20 units so that a handful of purchases cannot dominate, the segments name themselves:

> **Prompt**
>
> Rank each segment's products by lift, the product's share of the segment's units divided by its share of all units. Leave out products the segment bought fewer than 20 units of, and list the top four.

```python
share_in = units_by.div(units_by.sum(axis=1), axis=0)
share_all = M.sum() / M.to_numpy().sum()
for k in units_by.index:
    lift = (share_in.loc[k] / share_all)[units_by.loc[k] >= 20]
    top_lift = lift.sort_values(ascending=False).index[:4]
    print(f"Cluster {k}  top lift: {', '.join(top_lift)}")
```

```text
Cluster 0  top lift: Ultralight pack, Carabiner set, Avalanche beacon, Climbing harness
Cluster 1  top lift: Puzzle, Calendar, Picture book, Gift card
Cluster 2  top lift: Camp stove, Family tent, Cooler, Sleeping bag
Cluster 3  top lift: Gaiters, Arm sleeves, Shoe insoles, Race belt
```

Gear enthusiasts, gift buyers, family campers, and trail runners: the cross-tabulation against the truth confirms each label, with 608 of cluster 2's 653 customers true family campers. A name earned this way says what a segment buys more of than average. It does not say why, and it should be checked against the segment's profile on other fields, such as age and children in the household, before it goes into a plan. Lift comes back in Chapter 8, where it measures which products are bought together.
