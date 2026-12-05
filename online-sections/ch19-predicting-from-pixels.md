# Chapter 19 online section: Predicting from Pixels

Features with plain meanings are one way to use images. Another is to skip the features and let a model learn whatever in the pixels predicts the outcome. Pennhallow's product team wanted a tool that would tell a new seller, from the photos alone, whether a listing was likely to sell quickly.

> **Prompt**
>
> Shrink each photo to 12 by 12 pixels and use the 432 color values as predictors. Train a random forest to predict sold_within_7_days. Hold out a random 25 percent of the photos as a test set and report test accuracy.

```python
def pixels(fn):                                   # 12 x 12 x 3 = 432 values, scaled 0 to 1
    img = Image.open("data/photos/" + fn).convert("RGB").resize((12, 12))
    return np.asarray(img, dtype=float).ravel() / 255
X = np.vstack([pixels(f) for f in pf["photo_id"]])
y = pf.merge(lst, on="listing_id")["sold_within_7_days"].values
groups = pf["listing_id"].values
print("Share of photos whose listing sold within 7 days: %.3f" % y.mean())
Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=16)
rf = RandomForestClassifier(n_estimators=300, random_state=16).fit(Xtr, ytr)
print("Random split by photo:   test accuracy %.3f" % accuracy_score(yte, rf.predict(Xte)))
```

```text
Share of photos whose listing sold within 7 days: 0.517
Random split by photo:   test accuracy 0.844
```

The model classified 84 percent of test photos correctly, against the 52 percent that guessing the more common outcome would achieve. The assistant described the model as ready to pilot. It had followed the standard advice of Chapter 5 to judge a model on data it did not see while it was fitted.

> **What Went Wrong**
>
> The test photos were not unseen in the way that mattered. Each listing has three photos of the same product, taken a moment apart with slightly different framing. A random split by photo put about two of each listing's photos in the training set and the third in the test set. The forest had only to recognize a product it had already seen, its particular color and shape, and recall whether that listing sold. That is memory, not prediction, and it is useless for the tool's purpose, which is to judge a new seller's new product.
>
> The repair is to split by listing, so that all three photos of a listing fall on the same side:
>
> > **Prompt**
> >
> > Redo the test, but split by listing so that all three photos of a listing land on the same side. Report the test accuracy and the accuracy of always guessing the more common outcome in that test set.
>
> ```python
> tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=16).split(X, y, groups))
> rf2 = RandomForestClassifier(n_estimators=300, random_state=16).fit(X[tr], y[tr])
> print("Split by listing:        test accuracy %.3f" % accuracy_score(y[te], rf2.predict(X[te])))
> print("Majority-class baseline in that test set: %.3f" % max(y[te].mean(), 1 - y[te].mean()))
> ```
>
> ```text
> Split by listing:        test accuracy 0.516
> Majority-class baseline in that test set: 0.533
> ```
>
> Judged honestly, the model does no better than guessing. The pilot would have sent new sellers confident forecasts with no value, and the sellers who acted on them would have learned to distrust the platform's tools.

The same trap appears wherever data contain near-copies: several photos of one product, several clips of one speaker, several frames of one video, or reposts of one image. A model can learn the copy instead of the pattern. The rule is to split by the unit you want to predict for, here the listing, and the check is to ask what a test case shares with the training data. The honest model's failure also carries information. Thumbnails of 144 pixels and 225 training listings are too little to learn the modest effect that lighting has on selling speed. A pretrained embedding, which already encodes what photos look like, would give the model a far better starting point, and it would need the same grouped split.
