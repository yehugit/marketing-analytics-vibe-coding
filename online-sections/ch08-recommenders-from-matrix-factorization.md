# Chapter 8 online section: Recommenders from Matrix Factorization

The item-based method compares products two at a time. A second family of recommenders summarizes the whole purchase table at once, with the low-rank idea Chapter 6 used to segment customers by what they buy. **Matrix factorization** approximates the table of customers by products with the product of two much smaller tables: one gives each customer a score on a few **latent factors**, and the other gives each product a loading on the same factors. A factor is a taste the data reveal without being told about it, such as a liking for pasta nights or for coffee and tea. A customer's predicted interest in a product is the sum, over factors, of the customer's score times the product's loading. Methods of this kind won the Netflix Prize competition and remain central to large recommenders (Koren, Bell, and Volinsky 2009).

The **rank** of the factorization, the number of factors, is the analyst's choice. A rank of zero predicts the same thing for everyone, the average purchase rate of each product, which recommends the best sellers. A rank as large as the number of products can reproduce the training table exactly. Somewhere between, the factors capture the shared tastes and leave out the idiosyncratic purchases that will not repeat.

> **Prompt**
>
> Using the purchase table before April 1, 2025, center each product's column at its mean and compute a truncated singular value decomposition. For ranks 0, 2, 4, 6, 8, 12, 20, and 29, reconstruct the table, recommend each customer's three highest-scoring products not already bought, and report the training error and the hit rate on purchases made after April 1. Then choose the rank using only the training period, by splitting it at October 1, 2024.

```python
def svd_fit(Bt):
    Bm = Bt.to_numpy()
    mu = Bm.mean(axis=0)                             # each product's purchase rate
    U, d, Vt = np.linalg.svd(Bm - mu, full_matrices=False)
    return lambda k: U[:, :k] * d[:k] @ Vt[:k] + mu  # rank-k reconstruction

recon = svd_fit(Bt)
Bv, new_v = holdout(pd.Timestamp("2024-10-01"), pd.Timestamp("2025-03-31"))
recon_v = svd_fit(Bv)
ranks = [0, 2, 4, 6, 8, 12, 20, 29]
res = pd.DataFrame({
    "rank": ranks,
    "train_error": [((Btm - recon(k)) ** 2).mean() for k in ranks],
    "validation_hit": [hit_rate(recon_v(k), Bv, new_v) for k in ranks],
    "heldout_hit": [hit_rate(recon(k), Bt, new) for k in ranks]})
print(res.round({"train_error": 4, "validation_hit": 3, "heldout_hit": 3}).to_string(index=False))
k_best = res.loc[res["validation_hit"].idxmax(), "rank"]
print("Rank chosen on validation data:", k_best)
print("Held-out hit rate, item-based:", round(hit_rate(Btm @ St, Bt, new), 3),
      " factorization at chosen rank:", round(hit_rate(recon(k_best), Bt, new), 3))
```

```text
 rank  train_error  validation_hit  heldout_hit
    0       0.1450           0.435        0.437
    2       0.1107           0.486        0.465
    4       0.0889           0.558        0.562
    6       0.0746           0.575        0.576
    8       0.0657           0.558        0.547
   12       0.0489           0.501        0.500
   20       0.0183           0.299        0.293
   29       0.0001           0.174        0.081
Rank chosen on validation data: 6
Held-out hit rate, item-based: 0.58  factorization at chosen rank: 0.576
```

The validation split inside the training period chose six factors, and on the later purchases the six-factor model hit 57.6 percent, almost exactly the item-based method's 58.0 percent. Both beat the best sellers, which the rank-zero model reproduces at 43.7 percent, and both fall short of the 72.5 percent a recommender could reach if it knew each customer's true preferences. The first two factors are easy to read: each places fresh pasta, pasta sauce, and parmesan at one end, opposite saffron, truffle salt, and the pasta maker on the first factor and the coffees and teas on the second.

> **What Went Wrong**
>
> An assistant asked to "choose the number of factors that fits the data best" picked the rank with the smallest training error, 29. That model reproduces the training table almost perfectly, so every product a customer has not bought gets a score near zero, and the recommendations among those products are driven by rounding noise. Its hit rate on later purchases is 8.1 percent, worse than recommending at random. This is the overfitting of Chapter 5: training error always falls as the rank rises, so only accuracy on purchases the model did not see can choose the rank.

With 30 products the two methods are interchangeable, and the item-based method is easier to explain to a merchandiser. Factorization earns its place when the catalog has thousands of products and the purchase table is mostly empty, because a few factors can relate two products that no customer has yet bought together. It shares the item-based method's blind spots: it cannot recommend to a customer with no history, and it learns only from what customers were shown.

## Exercises

1. (Planted error.) An assistant reports that the six-factor recommender "explains only 48 percent of the variation in the purchase table" and recommends 20 factors, which explain 87 percent. Evaluate the recommendation with held-out hit rates and explain why variation explained cannot choose the rank.
2. Repeat the choice of rank for the factorization recommender with the validation split moved from October 1, 2024 to July 1, 2024. Does the chosen rank change? Report the whole validation curve, not only the chosen rank, and say how sensitive the recommendation is to the choice.
