# photo_features.py
# Measures brightness and background in each Pennhallow Market photo.
# Plain ASCII only.

import os
import numpy as np
import pandas as pd
from PIL import Image

photos = pd.read_csv(os.path.join("data", "photos.csv"))

def border(arr, w=6):
    return np.concatenate([arr[:w].reshape(-1, 3), arr[-w:].reshape(-1, 3),
                           arr[:, :w].reshape(-1, 3), arr[:, -w:].reshape(-1, 3)])

rows = []
for _, r in photos.iterrows():
    img = Image.open(os.path.join("data", "photos", r["photo_id"])).convert("RGB")
    gray = np.asarray(img.convert("L"), dtype=float)      # PIL luma: 0.299 R + 0.587 G + 0.114 B
    rgb = np.asarray(img, dtype=float)
    b = border(rgb)
    rows.append({
        "photo_id": r["photo_id"], "listing_id": r["listing_id"],
        "brightness": round(gray.mean(), 2),
        # version 1 background measure: share of border pixels that are near white
        "white_border_share": round(float(np.mean(b.min(axis=1) > 200)), 3),
        # version 2 background measure: border is plain (little variation)
        "border_sd": round(float(b.std(axis=0).mean()), 2),
    })

pd.DataFrame(rows).to_csv(os.path.join("data", "photo_features.csv"), index=False)
print(pd.DataFrame(rows).head(4).to_string(index=False))
