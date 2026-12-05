# Chapter 7 online section: Market Structure from Switching

Ratings and similarity judgments record what customers say. Purchase records show what they do, and one of the oldest ideas in marketing models is that the brands customers move between are the brands that compete (Lilien, Kotler, and Moorthy 1992). A household that buys Tidewick this week and Quenby next week has treated the two as substitutes. Across thousands of households, the pattern of such moves describes the **market structure**: which brands form a submarket, competing mainly with each other, and which stand apart. Urban, Johnson, and Hauser (1984) built a test of competitive market structure on exactly this logic, asking whether customers who lose access to a brand switch mostly within its hypothesized submarket.

The raw material is a **switching matrix**. Each row is the brand bought on one trip, each column the brand bought on the next trip by the same household, and each cell counts how often that sequence occurred. The diagonal counts repeat purchases, a measure of loyalty that Chapter 3 models in detail. The off-diagonal cells count switches.

The unit counted in a switching matrix is not a purchase but a transition, a purchase paired with the same household's next one. Household 1's ten trips show the step:

| Trip | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| Brand | Halcyra | Halcyra | Halcyra | Halcyra | Halcyra | Halcyra | Silvane | Silvane | Silvane | Marrowbay |

↓ *Pair each trip with the household's next trip: nine transitions*

| From | To | Transitions |
|---|---|---|
| Halcyra | Halcyra | 5 |
| Halcyra | Silvane | 1 |
| Silvane | Silvane | 2 |
| Silvane | Marrowbay | 1 |

Ten trips give nine transitions, not ten: the last trip has no next trip, and it must not be paired with the first trip of the next household in the file, an error one of this chapter's exercises examines. Across 20,000 households, 200,000 purchases give 180,000 transitions.

Fernhollow also bought a year of purchase records from a household panel: 20,000 households, ten trips each, 200,000 purchases in all. In these data each household rebuys its last brand half the time; otherwise it switches, choosing among the other brands in proportion to their size and to how close they sit on the true map. Brand size varies widely. Larkspring and Tidewick each hold about a quarter of purchases, while Quenby and Fennoway hold 3.6 and 2.5 percent.

> **Prompt**
>
> Using Fernhollow's panel purchases, count how often households switch from each brand to each other brand on consecutive trips, and build a perceptual map of the market from the switching.

```python
purch = pd.read_csv("data/purchases.csv").sort_values(["household_id", "trip"])
purch["next_brand"] = purch.groupby("household_id")["brand"].shift(-1)
sw = purch.dropna(subset=["next_brand"])              # one row per transition
N = pd.crosstab(sw.brand, sw.next_brand).loc[brands, brands]   # repeats on the diagonal
S = N.values.copy()
np.fill_diagonal(S, 0)                                # keep only the switches
sym = S + S.T                                         # switches in either direction
d = sym.max() - sym                                   # more switching = closer
np.fill_diagonal(d, 0)
map_raw, _ = classical_mds(d)
# Tidewick's competitors, with true distances for checking
true_d = pd.DataFrame(squareform(pdist(truth.loc[brands, ["wholesome", "premium"]])),
                      index=brands, columns=brands)
tw = pd.DataFrame({"raw_switches": sym[brands.index("Tidewick")],
                   "true_distance": true_d["Tidewick"].round(2)}, index=brands)
print(tw.drop("Tidewick").sort_values("raw_switches", ascending=False))
```

The most frequent pair of switches, 17,065 in both directions, was between Larkspring and Tidewick, and the assistant's map put the two close together. Asked which brand competes most with Tidewick, the assistant listed Larkspring, then Marrowbay.

```text
            raw_switches  true_distance
Larkspring         17065           2.12
Marrowbay           9576           1.36
Silvane             6480           1.55
Halcyra             5999           2.31
Quenby              3020           0.86
Coralith            1026           2.45
Fennoway             685           3.06
```

Two checks against the true map show how far the raw counts mislead:

```python
top = pd.DataFrame(sym, index=brands, columns=brands).idxmax()   # most frequent switching partner
closest = true_d.replace(0, np.inf).idxmin()                      # true closest competitor
print("Map distances vs true distances:",
      round(np.corrcoef(pdist(map_raw), squareform(true_d.values))[0, 1], 3))
print("Most frequent partner is the true closest for", (top == closest).sum(), "of 8 brands")
```

```text
Map distances vs true distances: 0.469
Most frequent partner is the true closest for 2 of 8 brands
```

> **What Went Wrong**
>
> Raw switching counts measure size as much as closeness. Larkspring and Tidewick are the two largest brands, so many households pass between them simply because many households buy them. In the true map the two are 2.12 units apart, farther than Quenby, Marrowbay, and Silvane are from Tidewick. Tidewick's closest rival is Quenby, 0.86 units away, which ranks fifth by raw switching because it is small.
>
> The map inherited the problem. Its distances correlate only 0.469 with the true distances, and taking the most frequent switching partner as each brand's closest competitor is right for only two of the eight brands. A Tidewick manager who read the map would defend against Larkspring and ignore the small brand that is actually taking its customers.
>
> The fix is to compare each count with what brand size alone would produce.

If customers chose their next brand without regard to similarity, the number of switches from brand i to brand j would be proportional to how often customers leave i and how often they arrive at j. The expected count is the row total times the column total divided by the total number of switches, the same calculation as the expected count in a test of independence. Dividing each observed count by its expected count gives a **switching index**: a value above 1 means the two brands trade customers more often than their sizes predict, a sign that customers see them as substitutes.

```python
E = np.outer(S.sum(axis=1), S.sum(axis=0)) / S.sum()   # expected switches if only size mattered
L = S / E                                              # switching index
np.fill_diagonal(L, np.nan)                            # no index for repeat purchases
Ls = pd.DataFrame((L + L.T) / 2, index=brands, columns=brands)   # average the two directions
d_lift = -np.log(Ls.values)                            # higher index = closer
d_lift = d_lift - np.nanmin(d_lift)                    # closest pair 0 apart
np.fill_diagonal(d_lift, 0)
map_lift, _ = classical_mds(d_lift)
print(Ls["Tidewick"].drop("Tidewick").sort_values(ascending=False).round(2))
```

```text
Quenby        1.81
Larkspring    1.57
Halcyra       1.29
Marrowbay     1.28
Silvane       1.25
Fennoway      0.64
Coralith      0.46
Name: Tidewick, dtype: float64
```

The index reverses the story. Tidewick's highest index is with Quenby, 1.81, and its index with Larkspring, 1.57, is high but second. A map built from the index (using minus the logarithm of the index as the dissimilarity) correlates 0.716 with the true distances, against 0.469 for raw counts, and the highest-index partner is the true closest competitor for five of the eight brands. Averaged across brands, the rank correlation between each brand's ordering of competitors and its true ordering rises from 0.42 to 0.65 (Figure 7.5).

[Figure 7.5: Maps of the eight brands from raw switching counts (left) and from the switching index (right). Generated by positioning/python/ch07_main.py]

The index is a large improvement, not a perfect one. A brand near the middle of the market, such as Marrowbay, trades customers with everyone, so its index is unremarkable with any single brand and its closest competitor is misidentified. Small brands generate few switches, so their indexes are noisy. And switching has causes besides similarity: households seek variety, follow promotions (Chapter 14), and buy for several people with different tastes. A switching map is therefore best read alongside a survey map. Where the two agree, as they largely do here, the manager can act with more confidence; where they disagree, the disagreement is itself a finding worth explaining.
