# Chapter 6 online section: Latent Classes in Survey Answers

Much segmentation data does not come as continuous measures. Surveys ask customers to agree or disagree, to pick from a list, or to choose among products. A bell-shaped mixture is the wrong tool for yes-or-no answers, but the same idea applies. **Latent class analysis** assumes that each respondent belongs to one of a few hidden classes and that each class has its own probability of answering yes to each question. Within a class, answers are assumed to be unrelated to one another; all the association among questions in the full sample comes from the mixing of classes. The approach has a long history in marketing segmentation, where it is used for survey answers, purchase records, and choices among products (Wedel and Kamakura 2000). Applied to choices, it becomes a **latent class choice model**: segments that differ in how much they value each product feature, a model Chapter 3 and Chapter 10 return to.

Ferncastle surveyed 1,500 customers with eight yes-or-no questions about how they shop: whether the brand matters to them, whether they read reviews, wait for sales, buy premium products, get outdoors weekly, compare prices, prefer shopping in a store, and like trying new gear. The answers were generated from three classes of known size, which lets the chapter check the model against the truth.

> **Prompt**
>
> ferncastle_survey.csv has one row per respondent and eight 0/1 answers. Fit latent class models with 1 to 5 classes, choose the number of classes by BIC, and describe each class by its share of respondents and its probability of answering yes to each question. Give me the number of respondents in each class.

The main Python libraries do not fit these models, so the assistant wrote the estimation directly, about 25 lines that alternate between computing each respondent's class probabilities and re-estimating the class profiles. The function comes first below, then the calls that matter:

```python
def lca(Y, K, starts=20, iters=500, tol=1e-8, seed=611):
    """Latent class model for 0/1 answers, fitted by EM from several random starts.
    Returns the best fit: log-likelihood, class shares, yes-probabilities,
    membership probabilities and BIC (lower is better)."""
    n, J = Y.shape
    rng = np.random.default_rng(seed)
    best = None
    for s in range(starts):
        pi = np.full(K, 1 / K)
        p = rng.uniform(0.2, 0.8, size=(K, J))
        ll_old = -np.inf
        for it in range(iters):
            logf = Y @ np.log(p).T + (1 - Y) @ np.log(1 - p).T + np.log(pi)
            mx = logf.max(axis=1, keepdims=True)
            ll = float(np.sum(mx[:, 0] + np.log(np.exp(logf - mx).sum(axis=1))))
            post = np.exp(logf - mx)
            post = post / post.sum(axis=1, keepdims=True)    # membership probabilities
            pi = post.mean(axis=0)                           # class shares
            p = np.clip((post.T @ Y) / post.sum(axis=0)[:, None], 1e-4, 1 - 1e-4)
            if ll - ll_old < tol:
                break
            ll_old = ll
        if best is None or ll > best["ll"]:
            best = {"ll": ll, "pi": pi, "p": p, "post": post}
    best["bic"] = -2 * best["ll"] + ((K - 1) + K * J) * np.log(n)
    return best

survey = pd.read_csv("data/ferncastle_survey.csv")
Y = survey.drop(columns="respondent_id").to_numpy()   # 1,500 x 8 array of answers
fits_lc = [lca(Y, K) for K in range(1, 6)]
print(pd.DataFrame({"classes": range(1, 6),
                    "loglik": [round(f["ll"], 1) for f in fits_lc],
                    "BIC": [round(f["bic"], 1) for f in fits_lc]}).to_string(index=False))
f3 = fits_lc[2]
ord3 = np.argsort(-f3["pi"])                          # largest class first
profile = pd.DataFrame(f3["p"][ord3].round(2), columns=survey.columns[1:])
profile.insert(0, "share", f3["pi"][ord3].round(3))
print(profile.to_string())
```

```text
 classes  loglik     BIC
       1 -8208.3 16475.0
       2 -7927.7 15979.7
       3 -7829.2 15848.6
       4 -7820.1 15896.1
       5 -7814.1 15950.0
   share  brand_matters  reads_reviews  waits_for_sale  buys_premium  outdoors_weekly  compares_prices  shops_in_store  likes_new_gear
0  0.487           0.78           0.68            0.32          0.80             0.78             0.38            0.39            0.79
1  0.334           0.30           0.86            0.84          0.18             0.49             0.78            0.41            0.34
2  0.179           0.43           0.14            0.46          0.23             0.21             0.32            0.75            0.40
```

This BIC is also computed so that lower is better; the three-class model wins, and three is the true number. The classes are easy to read. The first, about half the sample, cares about brands, buys premium gear, and gets outdoors often: call them performance seekers. The second reads reviews, waits for sales, and compares prices: value hunters. The third prefers the store and says yes to little else: casual browsers. The names come from the answer probabilities, not from the model, and a reader should check that each name fits every number in its row.

> **What Went Wrong**
>
> The assistant's report gave segment sizes by counting each respondent in the class with the highest probability: 757 performance seekers (50.5 percent), 500 value hunters (33.3 percent), and 243 casual browsers (16.2 percent). The store team used the last figure to size a program of in-store events. The counts look exact, but they are not what the model estimated. Adding up the membership probabilities gives class shares of 48.7, 33.4, and 17.9 percent; the true shares are 49.5, 31.5, and 19.0 percent.
>
> > **Prompt**
> >
> > Report each class's size two ways: the number of respondents whose most likely class it is, and the sum of the class's membership probabilities. Show both as shares, next to the true shares in ferncastle_survey_truth.csv.
>
> ```python
> post3 = f3["post"][:, ord3]                  # membership probabilities, largest class first
> modal = post3.argmax(axis=1)
> survey_truth = pd.read_csv("data/ferncastle_survey_truth.csv")
> names = ["Performance seekers", "Value hunters", "Casual browsers"]
> hard = np.bincount(modal, minlength=3)
> print(pd.DataFrame({"class": names,
>                     "hard_count": hard,
>                     "hard_share": (hard / len(Y)).round(3),
>                     "soft_share": post3.mean(axis=0).round(3),
>                     "true_share": survey_truth["true_class"].value_counts(normalize=True)
>                                   [names].round(3).values}).to_string(index=False))
> ```
>
> ```text
>               class  hard_count  hard_share  soft_share  true_share
> Performance seekers         757       0.505       0.487       0.495
>       Value hunters         500       0.333       0.334       0.315
>     Casual browsers         243       0.162       0.179       0.190
> ```
>
> Hard assignment distorts sizes because uncertain respondents are pushed into whichever class is most likely for them, and the largest class wins those close calls more often. Here 143 respondents have no class probability above 0.6. Only 53.8 percent of them were assigned to their true class, against 93.9 percent of respondents whose highest probability was 0.8 or more. The smallest class absorbs the loss: 243 casual browsers counted against 285 in truth, an undercount of about 15 percent.
>
> Those figures come from these lines:
>
> ```python
> maxp3 = post3.max(axis=1)
> true_idx = survey_truth["true_class"].map({c: i for i, c in enumerate(names)}).to_numpy()
> correct = modal == true_idx
> print("Respondents with no class probability above 0.6:", (maxp3 <= 0.6).sum())
> print("Share assigned to their true class: highest probability 0.6 or less",
>       round(correct[maxp3 <= 0.6].mean(), 3), "  0.8 or more", round(correct[maxp3 >= 0.8].mean(), 3))
> print("True casual browsers:", (true_idx == 2).sum())
> ```
>
> Running it prints:
>
> ```text
> Respondents with no class probability above 0.6: 143
> Share assigned to their true class: highest probability 0.6 or less 0.538   0.8 or more 0.939
> True casual browsers: 285
> ```
>
> The repair is to report segment sizes as sums of probabilities, to keep each respondent's probabilities in the customer record rather than a single label, and to flag respondents whose highest probability is low. Profiles of a class on other fields, such as spending, should weight each respondent by the probability of belonging to it.
