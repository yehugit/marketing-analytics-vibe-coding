# Chapter 18 online section: Words as Positions: Embeddings

The bag of words treats "burned" and "died" as unrelated columns, as different from each other as "burned" and "soap." People know that the first two mean nearly the same thing in a blender review. An **embedding** captures that knowledge by giving each word, or each text, a position in a space of a few dozen to a few thousand dimensions, placed so that words used in similar contexts sit close together. Closeness is usually measured by **cosine similarity**, the cosine of the angle between two positions, which is 1 for positions pointing the same way and 0 for unrelated ones.

The earliest practical embedding is **latent semantic analysis** (Deerwester et al. 1990). It compresses the weighted document-term matrix with the singular value decomposition that Chapter 7 used to map brands from their reviews. Words that appear in the same reviews end up near each other, even if they never appear together in any single review. For the Hollowell reviews, 50 dimensions keep 79 percent of the variation in the 141-word matrix:

> **Prompt**
>
> Compress the tf-idf matrix to 50 dimensions so that each word gets a position. For "died," "cracked," and "motor," list the five nearest words by cosine similarity, with the similarities.

```python
U, sv, Vt = np.linalg.svd(tfidf, full_matrices=False)
wv = Vt[:50].T * sv[:50]                  # one row per word

def nearest(w, n=5):
    v = wv[vocab == w][0]
    sims = wv @ v / (np.linalg.norm(wv, axis=1) * np.linalg.norm(v))
    order = [j for j in np.argsort(-sims) if vocab[j] != w][:n]
    return ", ".join(f"{vocab[j]} ({sims[j]:.2f})" for j in order)

for w in ["died", "cracked", "motor"]:
    print(f"Nearest to {w:<8} {nearest(w)}")
```

```text
Nearest to died     month (0.98), burned (0.98), weeks (0.96), failed (0.85), bang (0.76)
Nearest to cracked  transit (0.92), damaged (0.92), shipping (0.92), crushed (0.91), late (0.89)
Nearest to motor    quiet (0.77), month (0.54), speed (0.54), died (0.52), burned (0.51)
```

The positions have learned something real: "died" sits next to "burned" and "failed", and "cracked" sits with the vocabulary of shipping, which is where most cracked jars come from. They also show the problem of the previous section from another angle. "Motor" sits between the noise words and the failure words, because reviews of both kinds use it.

Embeddings make search by meaning possible. A query built from the words "motor died smoke" and compared with every review's position returns 200 reviews, of which 193 are truly about durability. Ninety-four of the 200 contain neither "died" nor "smoke"; they say the motor "burned out" or "gave out" instead. A keyword search would have missed all 94.

Modern embeddings go much further. Word2vec learns word positions by training a small network to predict each word from its neighbors in billions of words of text (Mikolov et al. 2013). Transformer models, the architecture behind today's language models, produce a position for a whole sentence or document that depends on context, so that "the motor is not loud" and "the motor is loud" land in different places (Vaswani et al. 2017). These models are trained once, at great expense, on enormous collections of text and then downloaded and used as they are. The workspace used to write this book could not download them, so the chapter's code uses latent semantic analysis, which runs on any computer. The chapter's GitHub folder includes an optional script that computes modern sentence embeddings for the same reviews, for readers whose computers can download a pretrained model.

Embeddings feed many of the methods in this book. They are inputs to prediction models (Chapter 5), they can be clustered into segments (Chapter 6), and they can place brands on perceptual maps built from what customers write (Chapter 7). Three cautions travel with them. Their dimensions have no labels, so an embedding can say that two reviews are similar but not in what respect. Words that appear in similar contexts include opposites: "quiet" and "loud" are both used about motors, so embeddings alone are a weak tool for sentiment. And a pretrained embedding carries the associations of the text it was trained on, including stereotypes about groups of people, which matters whenever its output affects how customers are treated.
