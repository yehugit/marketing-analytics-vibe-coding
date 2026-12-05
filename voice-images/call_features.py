# call_features.py
# Measures pitch, pauses, and speaking rate in each Larkspur Mobile call.
# Plain ASCII only.

import os
import numpy as np
import pandas as pd
import librosa

calls = pd.read_csv(os.path.join("data", "calls.csv"))

def median_f0(seg, sr):
    f0, voiced, _ = librosa.pyin(seg, fmin=60, fmax=400, sr=sr)
    return float(np.nanmedian(f0))

feats = []
for _, row in calls.iterrows():
    y, sr = librosa.load(os.path.join("data", "calls", row["file"]))  # default sr = 22050
    iv = librosa.effects.split(y, top_db=35)          # non-silent intervals, in samples
    gaps = (iv[1:, 0] - iv[:-1, 1]) / sr              # silence between intervals, seconds
    first_long = int(np.argmax(gaps > 0.6))           # end of the greeting
    greet = y[iv[0, 0]:iv[first_long, 1]]
    comp_iv = iv[first_long + 1:]
    comp = y[comp_iv[0, 0]:comp_iv[-1, 1]]
    comp_gaps = gaps[first_long + 1:]
    speak_time = float(np.sum(comp_iv[:, 1] - comp_iv[:, 0]) / sr)
    n_words = len(row["complaint_text"].split())
    f0_g = median_f0(greet, sr)
    f0_c = median_f0(comp, sr)
    feats.append({
        "call_id": row["call_id"],
        "f0_greeting_hz": round(f0_g, 1),
        "f0_complaint_hz": round(f0_c, 1),
        "pitch_rise_semitones": round(12 * np.log2(f0_c / f0_g), 2),
        "long_pauses": int(np.sum(comp_gaps > 0.4)),
        "pause_sec": round(float(np.sum(comp_gaps[comp_gaps > 0.4])), 2),
        "words_per_sec": round(n_words / speak_time, 2),
    })

out = calls.merge(pd.DataFrame(feats), on="call_id")
out.to_csv(os.path.join("data", "call_features.csv"), index=False)
print(out.drop(columns=["complaint_text", "file"]).head(4).to_string(index=False))
