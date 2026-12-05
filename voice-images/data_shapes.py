# Chapter 19: what one row stands for, from raw media to features
# Run from inside the voice-images/ folder:  python3 data_shapes.py
import numpy as np, pandas as pd, librosa
from PIL import Image

# ---- one call: samples -> frames -> one row ----
path = "data/calls/call_001.wav"
y, sr = librosa.load(path)
print("call_001: samples", len(y), "| rate", sr, "per second | seconds", round(len(y) / sr, 2))
print("first five samples:", np.round(y[1000:1005], 4))
f0, voiced, _ = librosa.pyin(y, fmin=60, fmax=400, sr=sr)
print("pitch frames:", len(f0), "| frame step (s)", round(512 / sr, 4),
      "| voiced frames", int(np.sum(~np.isnan(f0))), "| unvoiced (NaN)", int(np.sum(np.isnan(f0))))
voiced_idx = np.where(~np.isnan(f0))[0]
k = voiced_idx[10]
for i in [k - 2, k - 1, k, k + 1, k + 2]:
    print("  frame", i, "time", round(i * 512 / sr, 3), "f0", None if np.isnan(f0[i]) else round(float(f0[i]), 1))
gap = np.where(np.isnan(f0))[0]
print("example unvoiced frame:", gap[len(gap) // 2], "time", round(gap[len(gap) // 2] * 512 / sr, 3))

feat = pd.read_csv("data/call_features.csv")
print(feat.loc[feat.call_id == 1, ["call_id", "f0_greeting_hz", "f0_complaint_hz", "pitch_rise_semitones", "pause_sec", "words_per_sec"]])

# ---- one photo: pixels -> gray -> one row ----
img = Image.open("data/photos/L001_1.png").convert("RGB")
a = np.asarray(img)
print("\nL001_1.png: array shape", a.shape, "| numbers", a.size)
print("top-left 2 x 2 pixels (R, G, B):")
print(a[:2, :2, :])
print("pixels at the center:", a[a.shape[0] // 2, a.shape[1] // 2 - 1:a.shape[1] // 2 + 1, :])
g = np.asarray(img.convert("L"))
print("same pixels in gray:", g[:2, :2], "| center", g[g.shape[0] // 2, g.shape[1] // 2 - 1:g.shape[1] // 2 + 1])
pf = pd.read_csv("data/photo_features.csv")
print(pf[pf.photo_id == "L001_1.png"])

# ---- photos nest in listings ----
ph = pd.read_csv("data/photos.csv"); ls = pd.read_csv("data/listings.csv")
print("\nphotos", len(ph), "listings", len(ls), "photos per listing", ph.groupby("listing_id").size().unique())
print(ls[ls.listing_id == "L001"])
print(ph[ph.listing_id == "L001"])
thumb = np.asarray(img.resize((12, 12)))
print("12 x 12 thumbnail as predictors:", thumb.size, "numbers; first six:", thumb.reshape(-1)[:6])

# ---- unvoiced frames: missing, not zero ----
print("\ncall_001 median pitch, unvoiced frames as missing:", round(float(np.nanmedian(f0)), 1),
      "| as zero:", round(float(np.median(np.nan_to_num(f0, nan=0.0))), 1))
print("gray value of the center pixel with HD weights:",
      round(0.2126 * 108 + 0.7152 * 78 + 0.0722 * 176, 1), "| Pillow weights:",
      round(0.299 * 108 + 0.587 * 78 + 0.114 * 176, 1))
