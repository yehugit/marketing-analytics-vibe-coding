# Chapter 2: an earlier pandas version of the session analysis. Translation 1 computes gaps
# down the whole table (the mistake discussed in "Same Analysis in R"); translation 2 is correct.
# Run from the chapter folder:  python python/clickstream_sessions.py
import pandas as pd

ev = pd.read_csv("data/web_events.csv", parse_dates=["timestamp"])
ev = ev[~ev["user_agent"].str.contains("bot", case=False)]
ev = ev.sort_values(["user_id", "timestamp"]).reset_index(drop=True)

def conversion(df, session_col):
    s = (df.groupby(["device", session_col])["event_type"]
           .apply(lambda x: (x == "purchase").any()).reset_index(name="bought"))
    return s.groupby("device")["bought"].agg(sessions="size", conversion="mean")

TIMEOUT = pd.Timedelta(minutes=120)

# Translation 1: the gap is computed down the whole sorted table, not within each visitor
gap = ev["timestamp"].diff()
new = gap.isna() | (gap > TIMEOUT)
ev["session_flat"] = new.cumsum()
print("== diff() over the whole table ==")
print(conversion(ev, "session_flat").round(4))

# Translation 2: the gap is computed within each visitor, as the R code does with group_by()
gap_u = ev.groupby("user_id")["timestamp"].diff()
new_u = gap_u.isna() | (gap_u > TIMEOUT)
ev["session_user"] = ev["user_id"] + "-" + new_u.groupby(ev["user_id"]).cumsum().astype(str)
print("\n== diff() within each visitor ==")
print(conversion(ev, "session_user").round(4))
