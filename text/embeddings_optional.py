# Chapter 18 (optional): modern sentence embeddings for the Hollowell reviews.
# Requires downloading a pretrained model the first time it runs:
#   pip install sentence-transformers
# Not run in the workspace used to write the book (model downloads were blocked
# there); results will differ by model version.
import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

reviews = pd.read_csv("data/reviews.csv")
truth = pd.read_csv("data/reviews_truth.csv")
model = SentenceTransformer("all-MiniLM-L6-v2")
emb = model.encode(reviews["text"].tolist(), normalize_embeddings=True, show_progress_bar=True)

query = model.encode(["the motor stopped working"], normalize_embeddings=True)[0]
sims = emb @ query
top = np.argsort(-sims)[:200]
print("Top 200 reviews for 'the motor stopped working', by true topic:")
print(truth.set_index("review_id").loc[reviews["review_id"].iloc[top], "true_topic"].value_counts())

# Negation test: are these two sentences close?
a, b = model.encode(["The motor is loud.", "The motor is not loud."], normalize_embeddings=True)
print("Cosine similarity of 'loud' and 'not loud':", round(float(a @ b), 3))
