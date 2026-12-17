import json, io, contextlib, traceback

cells = []
def md(t): cells.append({"cell_type": "markdown", "metadata": {}, "source": t.strip("\n").splitlines(True)})
def code(t): cells.append({"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": t.strip("\n").splitlines(True)})

md("""
# Streamix recommender — the measured story

This notebook walks through the recommender in the order it was built: data, model,
evaluation, the negative result, and serving. Every number printed below is read from a
JSON file that was written by an actual run on the 32M dataset — nothing here is typed in
by hand.

Run order for the pipeline that produced those files:

```bash
python src/prep32.py            # ratings.csv -> sparse matrix
python src/prep32_ids.py        # per-rating indices in CSV order
python src/prep32_content.py    # TF-IDF -> LSA content vectors
python src/pipeline32.py --stage split
python src/pipeline32.py --stage als --epochs 4   # repeat; it resumes from disk
python src/pipeline32.py --stage eval
python src/cold32.py && python src/cold32b.py     # coverage + cold items
python src/final32.py --stage a && python src/final32.py --stage b --hists 5,20
```
""")

md("## 1. The data")
code("""
import os, sys
if not os.path.exists('work32'):      # notebook opened from notebooks/ : go to the project root
    os.chdir('..')
sys.path.insert(0, 'src')
import json, numpy as np, pandas as pd
m = json.load(open('work32/meta.json'))
c = json.load(open('work32/content_meta.json'))
s = json.load(open('work32/split_meta.json'))
print(f"ratings      {m['n_ratings']:,}")
print(f"users        {m['n_users']:,}")
print(f"movies       {m['n_items']:,}")
print(f"tf-idf vocab {c['tfidf_vocab']:,} -> LSA {c['lsa_dim']} dims ({c['explained_var']:.1%} variance)")
print(f"movies with TMDB metadata {c['tmdb_items']:,} | with MovieLens tags {c['tagged_items']:,}")
print(f"leave-last-out: {s['n_test']:,} test pairs, {s['n_val']:,} validation pairs")
""")

md("""
## 2. The model

Two signals plus a floor:

* **Implicit ALS** — 32 factors, confidence `1 + 15·rating`, L2 0.1, 8 sweeps. Every rated
  movie is a preference, every unrated movie a weak negative. One ALS user update is:

  `x_u = (YᵀY + Σ_i (c_ui − 1) y_i y_iᵀ + λI)⁻¹ Σ_i c_ui y_i`

  That same solve is what lets a brand-new user get a profile from their first few
  ratings (the "fold-in" experiment below).
* **Content** — TF-IDF over genres, TMDB keywords/cast/director/overview, MovieLens tags
  and a decade token, then LSA to 128 dims, centred. A user profile is the rating-weighted
  sum of the vectors of the movies they rated.
* **Popularity** — IMDb-style shrunk mean rating, used only as a floor.
""")
code("""
import inspect, sys
sys.path.insert(0, 'src')
from models import ImplicitALS
src = inspect.getsource(ImplicitALS.fit)
print("\\n".join(src.splitlines()[18:34]))
""")

md("""
## 3. Evaluation protocol

Temporal, never random. Test = each user's most recent rating, validation = the one before
it, train = everything older. Metrics are computed on a random 5,000 test users against
the full 84,432-movie catalogue with already-seen movies removed. Components and blend
weights are chosen on the validation slice only, then frozen and scored once on test.
""")
code("""
r = json.load(open('work32/eval.json'))
rows = [k for k in r if not k.startswith('_')]
print(f"{'model':<16}{'P@10':>8}{'R@10':>8}{'NDCG@10':>9}")
for k in rows:
    v = r[k]
    print(f"{k:<16}{v['precision@10']:>8.4f}{v['recall@10']:>8.4f}{v['ndcg@10']:>9.4f}")
print()
print("chosen weights (cf, content, popularity):", r['_meta']['weights'])
print("users evaluated:", r['_meta']['n_test_users'], "| train ratings:", f"{r['_meta']['n_train_ratings']:,}")
""")

md("""
## 4. The negative result, stated plainly

On 32M, **content hurts**. The validation grid picked 100% collaborative filtering, and
every blend that gives content weight scores worse. The reason is metadata coverage: only
4,633 of 84,432 movies have TMDB fields, so the content side is mostly genres and tags.
On the 1M dataset, where 59% of ratings had rich metadata, the same component added +23%
recall. Content is not useless — it is limited by what it is built from.
""")

md("### Where content does earn something: cold movies")
code("""
c = json.load(open('work32/cold_items32.json'))
print(f"movies with 1-20 ratings: {c['cold_items_1_to_20_ratings']:,} | test cases: {c['test_cases']}")
print(f"{'system':<26}{'R@10':>8}{'R@100':>8}{'R@1000':>9}{'median pct':>12}")
for k, v in c.items():
    if k.startswith('_') or k in ('cold_items_1_to_20_ratings', 'test_cases'): continue
    print(f"{k:<26}{v['recall@10']:>8.4f}{v['recall@100']:>8.4f}{v['recall@1000']:>9.4f}{v['median_rank_percentile']:>12.4f}")
""")

md("""
## 5. New users: how much history does CF need?

Each user is treated as brand new, given only their **N most recent** ratings, and asked to
predict their next one. The collaborative profile comes from a proper ALS fold-in (one
least-squares solve), not a sum of item vectors.
""")
code("""
b = json.load(open('work32/final_b.json'))
for n in sorted(b, key=lambda x: int(x)):
    row = b[n]
    print(f"N={n}  users={row['_meta']['users']:,}")
    for k in ('MostPopular', 'CF-foldin', 'ContentOnly', 'FINAL(item-only)', 'FINAL(user+item)'):
        if k in row:
            print(f"   {k:<20} R@10 {row[k]['recall@10']:.4f}   NDCG@10 {row[k]['ndcg@10']:.4f}")
""")

md("""
Reading it: with **5** ratings a collaborative profile already beats the most-popular list
by about 70%, and content alone is 3-5x worse than both. Giving content weight for a user
with few ratings (`FINAL(user+item)`) costs about 40% of recall — which is why the serving
rule keeps content at the item level only.

One trap worth knowing about: my first version of this experiment used each user's N
**oldest** ratings. Popularity won at every N, and that result was wrong — it was measuring
how stale a profile from years ago is, not cold start.
""")

md("## 6. Latency, measured")
code("""
f = json.load(open('artifacts32/latency_faiss.json'))
h = json.load(open('artifacts32/latency_http.json'))
print(f"FAISS index {f['index_items']:,} items x {f['dim']} dims")
print(f"  retrieval p50 {f['p50_ms']} ms | p95 {f['p95_ms']} ms over {f['requests']} queries")
print(f"FastAPI GET /recommend/{{user_id}}")
print(f"  HTTP p50 {h['p50_ms']} ms | p95 {h['p95_ms']} ms over {h['requests']} requests")
""")

md("## 7. A real top-10, from the exported artifacts")
code("""
X = np.load('artifacts32/als_user_factors.npy')
Y = np.load('artifacts32/als_item_factors.npy')
items = pd.read_csv('artifacts32/items.csv')
users = np.load('artifacts32/users.npy')
meta = json.load(open('artifacts32/model.json'))
u = int(np.where(users == 1)[0][0])
score = Y @ X[u]
top = np.argsort(-score)[:10]
print(items.iloc[top][['title', 'genres']].assign(score=score[top].round(3)).to_string(index=False))
""")

md("""
## 8. What this does not measure

* Only 5,000 of the 200,948 test users are scored; a full pass does not fit in this box's RAM.
* No hyper-parameter sweep of the ALS factors or regularisation: 32/0.1 was a single sensible choice.
* Offline ranking metrics are not the same as whether people like the list.
* The catalogue stops in October 2023; anything newer is invisible until the pipeline is re-run.
""")

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
      "language_info": {"name": "python", "version": "3.10"}}, "nbformat": 4, "nbformat_minor": 5}
json.dump(nb, open('notebooks/Streamix_recommender_walkthrough.ipynb', 'w'), indent=1)
print("wrote notebook with", len(cells), "cells")

# verify every code cell runs
ns = {}
for i, cl in enumerate(cells):
    if cl["cell_type"] != "code": continue
    src = "".join(cl["source"])
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            exec(compile(src, f"<cell {i}>", "exec"), ns)
        out = buf.getvalue()
        print(f"--- cell {i} OK ({len(out)} chars)")
        print(out[:600])
    except Exception:
        print(f"--- cell {i} FAILED"); traceback.print_exc()
