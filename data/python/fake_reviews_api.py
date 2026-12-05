# Chapter 2: Quillmere's review platform, simulated so that no live calls are made.
# The reviews are stored in data/review_db.csv (written by 06_api.R, seed 2063).
# fake_reviews_api(page) answers like a real API: 50 reviews per page, newest first,
# a next_page pointer that is None on the last page, and a rate limit of four
# requests, after which it answers status 429 until the client calls api_wait().
import pandas as pd

_db = pd.read_csv("data/review_db.csv")
N_REVIEWS = len(_db)
_state = {"calls_since_wait": 0}


def api_wait(seconds):
    # in real code: time.sleep(seconds)
    _state["calls_since_wait"] = 0


def reset_api():
    _state["calls_since_wait"] = 0


def fake_reviews_api(page=1, per_page=50):
    if _state["calls_since_wait"] >= 4:
        return {"status": 429, "retry_after": 2, "total_count": N_REVIEWS, "reviews": []}
    _state["calls_since_wait"] += 1
    rows = _db.iloc[(page - 1) * per_page: page * per_page]
    reviews = []
    for r in rows.itertuples():
        # reviews written before 2023 come from the old system, which called the field "stars"
        if r.date < "2023-01-01":
            reviews.append({"id": r.review_id, "date": r.date, "stars": int(r.rating)})
        else:
            reviews.append({"id": r.review_id, "date": r.date, "rating": int(r.rating)})
    next_page = page + 1 if page * per_page < N_REVIEWS else None
    return {"status": 200, "total_count": N_REVIEWS, "page": page,
            "next_page": next_page, "reviews": reviews}
