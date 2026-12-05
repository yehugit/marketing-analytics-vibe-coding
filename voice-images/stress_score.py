# stress_score.py
# Two ways to score stress in the Larkspur Mobile calls.
# Plain ASCII only.

import os
import numpy as np
import pandas as pd

d = pd.read_csv(os.path.join("data", "call_features.csv"))

# --- Version 1: the score the assistant first wrote ---------------------
# Higher pitch in the complaint means more stress, standardized across calls.
d["stress_score"] = (d["f0_complaint_hz"] - d["f0_complaint_hz"].mean()) / d["f0_complaint_hz"].std()
d["flag_v1"] = (d["stress_score"] > 0.5).astype(int)
print("Version 1: raw pitch score")
print(d.groupby("flag_v1")["churned_90d"].agg(calls="size", churn_rate="mean").round(3))
print("Correlation of score with churn: %.3f" % d["stress_score"].corr(d["churned_90d"]))

# Distribution check: is complaint pitch one group or two?
bins = [60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260]
print("\nCalls by complaint pitch (Hz):")
print(pd.cut(d["f0_complaint_hz"], bins).value_counts().sort_index().to_string())

# --- Version 2: change within the caller --------------------------------
# Compare each caller's complaint with the same caller's greeting.
d["stress_index"] = ((d["pitch_rise_semitones"] - d["pitch_rise_semitones"].mean()) / d["pitch_rise_semitones"].std()
                     + (d["pause_sec"] - d["pause_sec"].mean()) / d["pause_sec"].std()
                     + (d["words_per_sec"] - d["words_per_sec"].mean()) / d["words_per_sec"].std()) / 3
d["flag_v2"] = (d["stress_index"] > 0).astype(int)
print("\nVersion 2: within-caller change")
print(d.groupby("flag_v2")["churned_90d"].agg(calls="size", churn_rate="mean").round(3))
print("Correlation of index with churn: %.3f" % d["stress_index"].corr(d["churned_90d"]))

d.to_csv(os.path.join("data", "call_scores.csv"), index=False)
