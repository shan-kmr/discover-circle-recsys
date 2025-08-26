## Discover-Circle Recommender

End-to-end pipeline to build a two-tower recommender for social posts using a Movielens-style setup:

- **Dataset construction**: unify posts, build user–post interactions, tag posts with interest categories
- **Model training**: multi-task two-tower in PyTorch with text + tag features
- **Recommendations**: generate per-user top-K from new/unseen posts
- **Outputs**: CSVs enriched with post text, tag lists, and user interest summaries

Repo: [discover-circle-recsys](https://github.com/shan-kmr/discover-circle-recsys)


### 1) Environment setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
```

If you are on Apple Silicon and want PyTorch with MPS:
```bash
pip install torch torchvision torchaudio
```


### 2) Data inputs and what each file is

- `posts_merged_tagged.csv` (small, tracked): merged posts with one-hot interest tags (is_*)
- `user_interactions.csv` (tracked): Movielens-like interactions (user_id, post_id, like, bio, headline)
- `user_likes_sample.csv` (tracked): small sample of user likes (with `post_content` text)
- `user_likes_sample_tagged.csv` (tracked): tagged version of the above (generated)
- `recs_user_subset*.csv` (tracked): recommendation outputs (generated)

Large raw CSVs are NOT tracked (GitHub 100MB limit):
- `posts_unified.csv` (~166MB)
- `user_likes.csv` (~470MB)
- `user_likes_tagged.csv` (~578MB)

Place these large files next to the repo locally if you have them; they’re ignored by `.gitignore` by default. If you want them in GitHub, use Git LFS (see section 9).


### 3) Build unified datasets (items + interactions)

Script: `prepare_two_tower_datasets.py`

Inputs required:
- `posts_merged_tagged.csv` (in repo)
- `user_likes_tagged.csv` (large; provide locally)

Outputs written next to the script:
- `posts_unified.csv` (items catalog, adds `source_id`: 1=from likes, 2=merged posts)
- `user_interactions.csv` (one row per user–post with `like=1` plus `bio`, `headline`)

Run:
```bash
python3 prepare_two_tower_datasets.py
```


### 4) Post tagging (content → interest one-hots)

Script: `tag_posts.py`

- Auto-detects a text column, or specify explicitly via `--text-column`.
- Produces one-hot columns for leaf interests and group rollups (columns start with `is_`).

Example: tag the sample likes file (explicit text column is `post_content`):
```bash
python3 tag_posts.py \
  --input user_likes_sample.csv \
  --output user_likes_sample_tagged.csv \
  --text-column post_content
```


### 5) Train the two-tower model and generate recommendations

Script: `multitask_two_tower_torch.py`

Key behavior:
- Trains ONLY on interactions for posts where `source_id == 1` (posts from likes)
- Recommends ONLY from posts where `source_id == 2` (new/unseen pool)
- Item features: TF‑IDF over `text` + one-hot interest tags (`is_*`)
- User features: TF‑IDF over `bio + headline`

CLI flags:
- `--epochs` int (default 2)
- `--emb_dim` int (default 128) – reduce to speed up training
- `--item_tfidf_dim` int (default 512)
- `--user_tfidf_dim` int (default 256)
- `--user_ids` "comma,separated,list" – restrict to specific users
- `--random_users` N – sample N random users (used if `--user_ids` not set)
- `--topk` K – how many recommendations to save per user (default 50)

Typical run (10 epochs, 50 random users, smaller dims for speed):
```bash
python3 multitask_two_tower_torch.py \
  --epochs 10 \
  --emb_dim 96 \
  --item_tfidf_dim 192 \
  --user_tfidf_dim 96 \
  --random_users 50 \
  --topk 50
```

Outputs:
- `recs_user_subset.csv` – per user: `rank, user_id, post_id, score`
- Console prints top‑10 post_ids per user and epoch-by-epoch loss/Recall@10/RMSE


### 6) Enrich recommendations with post content

Join post text from items catalog (uses `posts_unified.csv`, local file). Example helper:
```bash
python3 - << 'PY'
import pandas as pd, os
base = os.path.dirname(__file__)
recs = pd.read_csv(os.path.join(base, 'recs_user_subset.csv'))
posts = pd.read_csv(os.path.join(base, 'posts_unified.csv'), usecols=['post_id','text'])
recs['post_id'] = recs['post_id'].astype(str)
posts['post_id'] = posts['post_id'].astype(str)
out = recs.merge(posts.rename(columns={'text':'post_content'}), on='post_id', how='left')
out.to_csv(os.path.join(base, 'recs_user_subset_with_text.csv'), index=False)
print('Wrote recs_user_subset_with_text.csv:', len(out))
PY
```


### 7) Add human‑readable tag lists per post

Turn one-hots into a comma-separated tag list per post and join:
```bash
python3 - << 'PY'
import pandas as pd, os
base = os.path.dirname(__file__)
recs = pd.read_csv(os.path.join(base, 'recs_user_subset_with_text.csv'))
hdr = pd.read_csv(os.path.join(base, 'posts_unified.csv'), nrows=0)
tag_cols = [c for c in hdr.columns if c.startswith('is_')]
posts = pd.read_csv(os.path.join(base, 'posts_unified.csv'), usecols=['post_id']+tag_cols)
for c in tag_cols:
    posts[c] = posts[c].fillna(0).astype(int)
name_map = {c: c[3:].replace('_',' ') for c in tag_cols}
posts['post_tags'] = posts[tag_cols].apply(
    lambda row: ', '.join([name_map[c] for c,v in row.items() if int(v)==1]) if row.sum()>0 else '',
    axis=1
)
joined = recs.merge(posts[['post_id','post_tags']], on='post_id', how='left')
joined.to_csv(os.path.join(base, 'recs_user_subset_with_text_and_tags.csv'), index=False)
print('Wrote recs_user_subset_with_text_and_tags.csv:', len(joined))
PY
```


### 8) Add user top interests (from tagged likes sample)

Tag the sample likes and aggregate per-user top group interests, then join:
```bash
python3 tag_posts.py \
  --input user_likes_sample.csv \
  --output user_likes_sample_tagged.csv \
  --text-column post_content

python3 - << 'PY'
import pandas as pd, os
base = os.path.dirname(__file__)
tagged = pd.read_csv(os.path.join(base, 'user_likes_sample_tagged.csv'))
tag_cols = [c for c in tagged.columns if c.startswith('is_')]
agg = tagged.groupby('user_id')[tag_cols].sum().reset_index()
rows = []
for _, r in agg.iterrows():
    counts = {c: int(r[c]) for c in tag_cols if int(r[c])>0}
    top = sorted(counts.items(), key=lambda x: -x[1])[:5]
    labels = [c[3:].replace('_',' ') for c,_ in top]
    rows.append((int(r['user_id']), ', '.join(labels)))
profile = pd.DataFrame(rows, columns=['user_id','user_top_interests'])
recs = pd.read_csv(os.path.join(base, 'recs_user_subset_with_text_and_tags.csv'))
out = recs.merge(profile, on='user_id', how='left')
out.to_csv(os.path.join(base, 'recs_user_subset_with_text_tags_and_user_interests.csv'), index=False)
print('Wrote recs_user_subset_with_text_tags_and_user_interests.csv:', len(out))
PY
```


### 9) Handling large files (GitHub)

Files >100MB are blocked by GitHub. Options:
- Keep them local (recommended) – already `.gitignore`d here
- Or use Git LFS:
```bash
brew install git-lfs  # macOS
git lfs install
git lfs track posts_unified.csv user_likes.csv user_likes_tagged.csv
git add .gitattributes posts_unified.csv user_likes.csv user_likes_tagged.csv
git commit -m "Track large CSVs via LFS"
git push
```


### 10) Troubleshooting

- **Empty vocabulary (TF‑IDF) on tiny subsets**: Increase `--random_users`, ensure bios/headlines exist, or reduce `--user_tfidf_dim`.
- **Zero Recall@10 on small samples**: Not unusual for very small training sets. Increase users/epochs or dims.
- **Slow training**: Lower `--emb_dim`, `--item_tfidf_dim`, `--user_tfidf_dim`, and/or reduce epochs.
- **Memory**: Use smaller TF‑IDF dims or fewer users; n-grams are (1,2) by default.


### 11) Quick start (copy/paste)

```bash
# 0) Install
python3 -m venv .venv && source .venv/bin/activate
pip install -U pip && pip install -r requirements.txt

# 1) Prepare datasets (requires local user_likes_tagged.csv)
python3 prepare_two_tower_datasets.py

# 2) Train + recommend (10 epochs, random 50 users)
python3 multitask_two_tower_torch.py \
  --epochs 10 --emb_dim 96 --item_tfidf_dim 192 --user_tfidf_dim 96 \
  --random_users 50 --topk 50

# 3) Enrich with text
python3 - << 'PY'
import pandas as pd, os
base = os.path.dirname(__file__)
recs = pd.read_csv(os.path.join(base, 'recs_user_subset.csv'))
posts = pd.read_csv(os.path.join(base, 'posts_unified.csv'), usecols=['post_id','text'])
recs['post_id'] = recs['post_id'].astype(str); posts['post_id'] = posts['post_id'].astype(str)
recs.merge(posts.rename(columns={'text':'post_content'}), on='post_id', how='left').to_csv(os.path.join(base,'recs_user_subset_with_text.csv'), index=False)
PY

# 4) Add tag lists
python3 - << 'PY'
import pandas as pd, os
base = os.path.dirname(__file__)
recs = pd.read_csv(os.path.join(base, 'recs_user_subset_with_text.csv'))
hdr = pd.read_csv(os.path.join(base, 'posts_unified.csv'), nrows=0)
tag_cols = [c for c in hdr.columns if c.startswith('is_')]
posts = pd.read_csv(os.path.join(base, 'posts_unified.csv'), usecols=['post_id']+tag_cols)
for c in tag_cols: posts[c]=posts[c].fillna(0).astype(int)
name_map={c:c[3:].replace('_',' ') for c in tag_cols}
posts['post_tags']=posts[tag_cols].apply(lambda r:', '.join([name_map[c] for c,v in r.items() if int(v)==1]) if r.sum()>0 else '', axis=1)
recs.merge(posts[['post_id','post_tags']], on='post_id', how='left').to_csv(os.path.join(base,'recs_user_subset_with_text_and_tags.csv'), index=False)
PY

# 5) Add user top interests from sample
python3 tag_posts.py --input user_likes_sample.csv --output user_likes_sample_tagged.csv --text-column post_content
python3 - << 'PY'
import pandas as pd, os
base=os.path.dirname(__file__)
t=pd.read_csv(os.path.join(base,'user_likes_sample_tagged.csv'))
cols=[c for c in t.columns if c.startswith('is_')]
agg=t.groupby('user_id')[cols].sum().reset_index()
rows=[]
for _,r in agg.iterrows():
    cts={c:int(r[c]) for c in cols if int(r[c])>0}; top=sorted(cts.items(), key=lambda x:-x[1])[:5]
    rows.append((int(r['user_id']), ', '.join([c[3:].replace('_',' ') for c,_ in top])))
profile=pd.DataFrame(rows, columns=['user_id','user_top_interests'])
pd.read_csv(os.path.join(base,'recs_user_subset_with_text_and_tags.csv')).merge(profile, on='user_id', how='left').to_csv(os.path.join(base,'recs_user_subset_with_text_tags_and_user_interests.csv'), index=False)
PY
```


