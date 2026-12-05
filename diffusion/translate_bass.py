# Python translation of the Bass fit. Run from inside the diffusion folder.
import warnings
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

sales = pd.read_csv("data/copperline_monthly.csv")
truth = pd.read_csv("data/copperline_truth.csv").iloc[0]

def bass_F(t, p, q):
    return (1 - np.exp(-(p + q) * t)) / (1 + (q / p) * np.exp(-(p + q) * t))

def bass_n(t, m, p, q):
    return m * (bass_F(t, p, q) - bass_F(t - 1, p, q))

def peak(p, q):
    return np.log(q / p) / (p + q)

rows = []
for months in (18, 48):
    d = sales[sales.month <= months]
    t, y = d.month.values.astype(float), d.adopters.values.astype(float)
    # faithful translation: same starting values as the R script
    start = [2 * d.cumulative.max(), 0.01, 0.2]
    est, _ = curve_fit(bass_n, t, y, p0=start,
                       bounds=([d.cumulative.max(), 1e-6, 1e-6], [1e7, 1, 3]))
    rows.append(("curve_fit, R starting values", months, *est, peak(est[1], est[2])))
    # the translation an assistant might write: no starting values
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            est0, _ = curve_fit(bass_n, t, y)
            rows.append(("curve_fit, no starting values", months, *est0,
                         peak(est0[1], est0[2]) if est0[1] > 0 and est0[2] > 0 else np.nan))
        except Exception as e:
            rows.append(("curve_fit, no starting values", months, np.nan, np.nan, np.nan, np.nan))
            print("no-start fit failed:", type(e).__name__, e)

out = pd.DataFrame(rows, columns=["method", "months", "m", "p", "q", "peak"])
pd.set_option("display.width", 120)
print(out.round({"m": 0, "p": 4, "q": 3, "peak": 1}).to_string(index=False))
print(f"truth: m={truth.m:.0f} p={truth.p} q={truth.q} peak={truth.peak_month:.1f}")
out.to_csv("data/python_bass_estimates.csv", index=False)
