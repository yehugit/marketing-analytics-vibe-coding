# ch19_main.py
# Chapter 19, What Do Voices and Pictures Reveal? -- the chapter's Python code blocks,
# verbatim and in the order they appear in the text. Run from the chapter folder
# (voice-images): python python/ch19_main.py
# Plain ASCII only.

# ---- Block 1: The Larkspur Calls ----
import librosa
import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from PIL import Image
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, cohen_kappa_score
from sklearn.model_selection import train_test_split, GroupShuffleSplit

path = "data/calls/call_001.wav"               # the first call
y, sr = librosa.load(path)                     # resamples to 22,050 per second by default
iv = librosa.effects.split(y, top_db=35)       # stretches of sound, in samples
gaps = (iv[1:, 0] - iv[:-1, 1]) / sr           # silences between them, in seconds
first_long = int(np.argmax(gaps > 0.6))        # the silence after the greeting
seg = y[iv[first_long + 1, 0]:iv[-1, 1]]       # the complaint
f0, voiced, _ = librosa.pyin(seg, fmin=60, fmax=400, sr=sr)
median_pitch = np.nanmedian(f0)                # unvoiced frames are NaN

# ---- Block 2 ----
calls = pd.read_csv("data/calls.csv")
def median_f0(seg, sr):
    f0, voiced, _ = librosa.pyin(seg, fmin=60, fmax=400, sr=sr)
    return float(np.nanmedian(f0))                 # unvoiced frames are NaN

feats = []
for _, row in calls.iterrows():
    path = "data/calls/" + row["file"]
    y, sr = librosa.load(path)                     # resamples to 22,050 per second by default
    iv = librosa.effects.split(y, top_db=35)       # stretches of sound, in samples
    gaps = (iv[1:, 0] - iv[:-1, 1]) / sr           # silences between them, in seconds
    first_long = int(np.argmax(gaps > 0.6))        # the silence after the greeting
    greet = y[iv[0, 0]:iv[first_long, 1]]
    comp_iv = iv[first_long + 1:]
    comp = y[comp_iv[0, 0]:comp_iv[-1, 1]]
    comp_gaps = gaps[first_long + 1:]
    speak_time = float(np.sum(comp_iv[:, 1] - comp_iv[:, 0]) / sr)
    f0_g, f0_c = median_f0(greet, sr), median_f0(comp, sr)
    feats.append({"call_id": row["call_id"],
                  "f0_greeting_hz": round(f0_g, 1),
                  "f0_complaint_hz": round(f0_c, 1),
                  "pitch_rise_semitones": round(12 * np.log2(f0_c / f0_g), 2),
                  "long_pauses": int(np.sum(comp_gaps > 0.4)),
                  "pause_sec": round(float(np.sum(comp_gaps[comp_gaps > 0.4])), 2),
                  "words_per_sec": round(len(row["complaint_text"].split()) / speak_time, 2)})

out = calls.merge(pd.DataFrame(feats), on="call_id")
out.to_csv("data/call_features.csv", index=False)
print(out.drop(columns=["complaint_text", "file"]).head(4).to_string(index=False))

# ---- Block 3: A Stress Score That Measured Something Else ----
d = pd.read_csv("data/call_features.csv")
d["stress_score"] = (d["f0_complaint_hz"] - d["f0_complaint_hz"].mean()) / d["f0_complaint_hz"].std()
d["flag_v1"] = (d["stress_score"] > 0.5).astype(int)
print(d.groupby("flag_v1")["churned_90d"].agg(calls="size", churn_rate="mean").round(3))
print("Correlation of score with churn: %.3f" % d["stress_score"].corr(d["churned_90d"]))

# ---- Block 4 ----
bins = [60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260]
print("Calls by complaint pitch (Hz):")
print(pd.cut(d["f0_complaint_hz"], bins).value_counts().sort_index().to_string())

# ---- Block 5 ----
z = lambda x: (x - x.mean()) / x.std()
d["stress_index"] = (z(d["pitch_rise_semitones"]) + z(d["pause_sec"]) + z(d["words_per_sec"])) / 3
d["flag_v2"] = (d["stress_index"] > 0).astype(int)
print(d.groupby("flag_v2")["churned_90d"].agg(calls="size", churn_rate="mean").round(3))
print("Correlation of index with churn: %.3f" % d["stress_index"].corr(d["churned_90d"]))

# ---- Block 6: The Pennhallow Photos ----
def border(arr, w=6):                                          # a strip six pixels wide around the edge
    return np.concatenate([arr[:w].reshape(-1, 3), arr[-w:].reshape(-1, 3),
                           arr[:, :w].reshape(-1, 3), arr[:, -w:].reshape(-1, 3)])

img = Image.open("data/photos/L001_1.png").convert("RGB")     # the first photo
b = border(np.asarray(img, dtype=float))
gray = np.asarray(img.convert("L"), dtype=float)          # 0.299 R + 0.587 G + 0.114 B
brightness = gray.mean()
white_border_share = np.mean(b.min(axis=1) > 200)          # v1: border pixels that are near white
border_sd = b.std(axis=0).mean()                           # v2: how much the border varies

# ---- Block 7 ----
photos = pd.read_csv("data/photos.csv")

rows = []
for _, r in photos.iterrows():
    img = Image.open("data/photos/" + r["photo_id"]).convert("RGB")
    b = border(np.asarray(img, dtype=float))
    gray = np.asarray(img.convert("L"), dtype=float)          # 0.299 R + 0.587 G + 0.114 B
    brightness = gray.mean()
    white_border_share = np.mean(b.min(axis=1) > 200)          # v1: border pixels that are near white
    border_sd = b.std(axis=0).mean()                           # v2: how much the border varies
    rows.append({"photo_id": r["photo_id"], "listing_id": r["listing_id"],
                 "brightness": round(brightness, 2),
                 "white_border_share": round(float(white_border_share), 3),
                 "border_sd": round(float(border_sd), 2)})

pf = pd.DataFrame(rows)
pf.to_csv("data/photo_features.csv", index=False)
print(pf.head(4).to_string(index=False))

# ---- Block 8: Checking a Measure Against People ----
coders = pd.read_csv("data/coder_labels.csv")      # 150 photos with the coders' final label
chk = pf.merge(coders, on="photo_id")
chk["v1_white"] = (chk["white_border_share"] > 0.5).astype(int)
chk["v2_plain"] = (chk["border_sd"] < 2).astype(int)
for v in ["v1_white", "v2_plain"]:
    print("%s: agreement %.3f, kappa %.3f" % (v, accuracy_score(chk["coder_plain_bg"], chk[v]),
                                              cohen_kappa_score(chk["coder_plain_bg"], chk[v])))
miss = chk[(chk["coder_plain_bg"] == 1) & (chk["v1_white"] == 0)]
hit = chk[(chk["coder_plain_bg"] == 1) & (chk["v1_white"] == 1)]
print("Plain backgrounds missed by v1: %d, mean brightness %.1f (vs %.1f for those caught)"
      % (len(miss), miss["brightness"].mean(), hit["brightness"].mean()))

# ---- Block 9 ----
for a, b in [("coder_a", "coder_b"), ("v2_plain", "coder_a"), ("v2_plain", "coder_b")]:
    print("%-8s vs %-8s kappa %.3f" % (a, b, cohen_kappa_score(chk[a], chk[b])))

# ---- Block 10: Photos and Price ----
lst = pd.read_csv("data/listings.csv")
ls = pf.groupby("listing_id")[["brightness", "white_border_share"]].mean().reset_index()
ls = ls.merge(lst, on="listing_id")
z = lambda x: (x - x.mean()) / x.std()
ls["photo_score"] = (z(ls["brightness"]) + z(ls["white_border_share"])) / 2
m1 = smf.ols("price ~ photo_score", data=ls).fit()
print("Price on photo score:            slope %.2f (se %.2f)" % (m1.params["photo_score"], m1.bse["photo_score"]))

# ---- Block 11 ----
m2 = smf.ols("price ~ photo_score + seller_professional", data=ls).fit()
print("Adding professional-seller flag: slope %.2f (se %.2f)" % (m2.params["photo_score"], m2.bse["photo_score"]))
print("Correlation of photo score with professional seller: %.2f" % ls["photo_score"].corr(ls["seller_professional"]))

# ---- Block 12: Predicting from Pixels ----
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

# ---- Block 13 ----
tr, te = next(GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=16).split(X, y, groups))
rf2 = RandomForestClassifier(n_estimators=300, random_state=16).fit(X[tr], y[tr])
print("Split by listing:        test accuracy %.3f" % accuracy_score(y[te], rf2.predict(X[te])))
print("Majority-class baseline in that test set: %.3f" % max(y[te].mean(), 1 - y[te].mean()))
