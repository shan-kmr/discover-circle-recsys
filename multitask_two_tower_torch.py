import os
import argparse
from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.feature_extraction.text import TfidfVectorizer


def load_circle_data(base_dir: str) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Load interactions and items for the Circle datasets.

    Returns:
        interactions_df: columns [user_id, post_id, like, bio, headline]
        items_df: posts catalog with columns including [post_id, source_id, text, is_* tags]
    """
    interactions_path = os.path.join(base_dir, "user_interactions.csv")
    items_path = os.path.join(base_dir, "posts_unified.csv")

    interactions_df = pd.read_csv(interactions_path, low_memory=False)
    items_df = pd.read_csv(items_path, low_memory=False)

    # Ensure string ids for consistent mapping
    interactions_df["post_id"] = interactions_df["post_id"].astype(str)
    items_df["post_id"] = items_df["post_id"].astype(str)
    return interactions_df, items_df


def build_mappings(interactions_df: pd.DataFrame, items_df: pd.DataFrame) -> Tuple[Dict[int, int], Dict[str, int]]:
    users = sorted(interactions_df.user_id.dropna().unique().tolist())
    items = sorted(items_df.post_id.dropna().unique().tolist())
    user_to_idx: Dict[int, int] = {int(u): i for i, u in enumerate(users)}
    item_to_idx: Dict[str, int] = {m: i for i, m in enumerate(items)}
    return user_to_idx, item_to_idx


class InteractionsDataset(Dataset):
    def __init__(self, df: pd.DataFrame, user_to_idx: Dict[int, int], item_to_idx: Dict[str, int]):
        self.user_idx = df.user_id.map(user_to_idx).values.astype(np.int64)
        self.item_idx = df.post_id.map(item_to_idx).values.astype(np.int64)
        self.ratings = df.like.values.astype(np.float32)

    def __len__(self) -> int:
        return len(self.ratings)

    def __getitem__(self, idx: int):
        return self.user_idx[idx], self.item_idx[idx], self.ratings[idx]


def split_train_test(inter_df: pd.DataFrame, frac_test: float = 0.2) -> Tuple[pd.DataFrame, pd.DataFrame]:
    df = inter_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    if len(df) <= 1:
        # For tiny datasets, put all in train to avoid empty sampler
        return df.reset_index(drop=True), df.iloc[0:0].reset_index(drop=True)
    cut = int(len(df) * (1.0 - frac_test))
    if cut == 0:
        cut = 1
    return df.iloc[:cut].reset_index(drop=True), df.iloc[cut:].reset_index(drop=True)


class MultiTaskTwoTower(nn.Module):
    def __init__(self, num_users: int, num_items: int, emb_dim: int = 128, use_mlp: bool = True, genre_dim: int = 0, tfidf_dim: int = 0, user_tfidf_dim: int = 0):
        super().__init__()
        self.user_emb = nn.Embedding(num_users, emb_dim)
        self.item_emb = nn.Embedding(num_items, emb_dim)
        nn.init.normal_(self.user_emb.weight, std=0.1)
        nn.init.normal_(self.item_emb.weight, std=0.1)

        if use_mlp:
            user_in_dim = emb_dim + (user_tfidf_dim if user_tfidf_dim > 0 else 0)
            self.user_mlp = nn.Sequential(nn.Linear(user_in_dim, 256), nn.ReLU(), nn.Linear(256, emb_dim))
            in_dim = emb_dim + (genre_dim if genre_dim > 0 else 0) + (tfidf_dim if tfidf_dim > 0 else 0)
            self.item_mlp = nn.Sequential(nn.Linear(in_dim, 256), nn.ReLU(), nn.Linear(256, emb_dim))
        else:
            self.user_mlp = nn.Identity()
            self.item_mlp = nn.Identity()

        # Rating head (takes concat of user+item embeddings)
        self.rating_head = nn.Sequential(nn.Linear(emb_dim * 2, 128), nn.ReLU(), nn.Linear(128, 1))

    def forward(self, u_ids: torch.Tensor, i_ids: torch.Tensor, i_genres: torch.Tensor = None, i_tfidf: torch.Tensor = None, u_tfidf: torch.Tensor = None):
        u_core = self.user_emb(u_ids)
        if u_tfidf is not None:
            u_core = torch.cat([u_core, u_tfidf], dim=-1)
        u = F.normalize(self.user_mlp(u_core), dim=-1)
        i_core = self.item_emb(i_ids)
        if i_genres is not None:
            i_core = torch.cat([i_core, i_genres.float()], dim=-1)
        if i_tfidf is not None:
            i_core = torch.cat([i_core, i_tfidf], dim=-1)
        i = F.normalize(self.item_mlp(i_core), dim=-1)
        # Retrieval scores (dot product)
        retrieval_logits = u @ i.T  # used for in-batch softmax
        # Rating prediction for matched pairs (diagonal)
        pair_concat = torch.cat([u, i], dim=-1)
        rating_pred = self.rating_head(pair_concat).squeeze(-1)
        return retrieval_logits, rating_pred

    def encode_users(self, u_ids: torch.Tensor, u_tfidf: torch.Tensor = None) -> torch.Tensor:
        u_core = self.user_emb(u_ids)
        if u_tfidf is not None:
            u_core = torch.cat([u_core, u_tfidf], dim=-1)
        return F.normalize(self.user_mlp(u_core), dim=-1)

    def encode_items(self, i_ids: torch.Tensor, i_genres: torch.Tensor = None, i_tfidf: torch.Tensor = None) -> torch.Tensor:
        i_core = self.item_emb(i_ids)
        if i_genres is not None:
            i_core = torch.cat([i_core, i_genres.float()], dim=-1)
        if i_tfidf is not None:
            i_core = torch.cat([i_core, i_tfidf], dim=-1)
        return F.normalize(self.item_mlp(i_core), dim=-1)


def evaluate_recall_at_k(
    model: MultiTaskTwoTower,
    user_pos_train: List[Set[int]],
    test_pairs: List[Tuple[int, int]],
    num_items: int,
    k: int = 10,
    device: str = "cpu",
    item_genre_t: torch.Tensor = None,
    item_tfidf_t: torch.Tensor = None,
    user_tfidf_t: torch.Tensor = None,
) -> float:
    model.eval()
    with torch.no_grad():
        all_item_ids = torch.arange(num_items, device=device)
        g_all = item_genre_t.to(device) if item_genre_t is not None else None
        t_all = item_tfidf_t.to(device) if item_tfidf_t is not None else None
        all_item_vecs = model.encode_items(all_item_ids, g_all, t_all)

        user_test: Dict[int, Set[int]] = {}
        for u, i in test_pairs:
            user_test.setdefault(u, set()).add(i)

        hits, total = 0, 0
        for u, pos_items in user_test.items():
            u_id = torch.tensor([u], device=device)
            u_t = user_tfidf_t[u_id].to(device) if user_tfidf_t is not None else None
            u_vec = model.encode_users(u_id, u_t)
            scores = (all_item_vecs @ u_vec[0]).cpu().numpy()
            for i_train in user_pos_train[u]:
                scores[i_train] = -1e9
            topk_idx = np.argpartition(-scores, kth=min(k, len(scores) - 1))[:k]
            topk_idx = topk_idx[np.argsort(-scores[topk_idx])]
            recs = set(topk_idx.tolist())
            hits += len(recs.intersection(pos_items))
            total += len(pos_items)
        return hits / total if total > 0 else 0.0


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--item_tfidf_dim", type=int, default=512)
    parser.add_argument("--user_tfidf_dim", type=int, default=256)
    parser.add_argument("--emb_dim", type=int, default=128)
    parser.add_argument("--user_ids", type=str, default="", help="Comma-separated user IDs to train/evaluate on")
    parser.add_argument("--random_users", type=int, default=0, help="If >0 and no user_ids given, sample N random users")
    parser.add_argument("--topk", type=int, default=50)
    args = parser.parse_args()

    base_dir = os.path.dirname(os.path.abspath(__file__))
    device = "cpu"

    print("Loading data...")
    interactions_df, items_df = load_circle_data(base_dir)

    # Filter interactions to source_id = 1 posts for training
    item_source = items_df.set_index("post_id")["source_id"].to_dict()
    interactions_df = interactions_df[interactions_df["post_id"].map(item_source).fillna(0) == 1].reset_index(drop=True)

    # Optional: filter to specified user_ids
    user_subset: List[int] = []
    if args.user_ids:
        try:
            user_subset = [int(x.strip()) for x in args.user_ids.split(",") if x.strip()]
        except Exception:
            user_subset = []
    if user_subset:
        interactions_df = interactions_df[interactions_df["user_id"].isin(user_subset)].reset_index(drop=True)
    elif int(args.random_users) > 0:
        uniq_users = interactions_df["user_id"].dropna().unique().tolist()
        if len(uniq_users) > 0:
            rng = np.random.default_rng(42)
            sampled = rng.choice(uniq_users, size=min(int(args.random_users), len(uniq_users)), replace=False)
            interactions_df = interactions_df[interactions_df["user_id"].isin(sampled)].reset_index(drop=True)

    user_to_idx, item_to_idx = build_mappings(interactions_df, items_df)
    num_users = len(user_to_idx)
    num_items = len(item_to_idx)

    train_df, test_df = split_train_test(interactions_df, frac_test=0.2)

    # Build interactions for retrieval evaluation
    def build_pairs(df: pd.DataFrame) -> Tuple[List[Tuple[int, int]], List[Set[int]]]:
        pairs: List[Tuple[int, int]] = []
        user_pos: List[Set[int]] = [set() for _ in range(num_users)]
        for _, row in df.iterrows():
            u = user_to_idx.get(int(row.user_id))
            i = item_to_idx.get(row.post_id)
            if i is None:
                continue
            pairs.append((u, i))
            user_pos[u].add(i)
        return pairs, user_pos

    train_pairs, user_pos_train = build_pairs(train_df)
    test_pairs, _ = build_pairs(test_df)

    # Datasets/loaders for rating regression (reuse same tuples)
    train_rating_ds = InteractionsDataset(train_df, user_to_idx, item_to_idx)
    bs = int(min(1024, max(1, len(train_rating_ds))))
    loader = DataLoader(train_rating_ds, batch_size=bs, shuffle=True, drop_last=False)

    # Build item tag multi-hot from is_* columns
    tag_cols = [c for c in items_df.columns if c.startswith("is_")]
    idx_to_item = {v: k for k, v in item_to_idx.items()}
    if len(tag_cols) > 0:
        tag_mat = items_df.set_index("post_id")[tag_cols].fillna(0).astype(int)
        item_tags = np.zeros((num_items, len(tag_cols)), dtype=np.float32)
        for idx in range(num_items):
            pid = idx_to_item[idx]
            if pid in tag_mat.index:
                item_tags[idx] = tag_mat.loc[pid].values.astype(np.float32)
        item_genre_t = torch.from_numpy(item_tags)
        genre_dim = item_genre_t.shape[1]
    else:
        item_genre_t = None
        genre_dim = 0

    # Build TF-IDF over item texts
    texts = items_df.set_index("post_id")["text"].fillna("")
    tfidf_items = TfidfVectorizer(max_features=args.item_tfidf_dim, ngram_range=(1, 2), lowercase=True)
    tfidf_mat = tfidf_items.fit_transform(texts.values)
    item_tfidf = np.zeros((num_items, tfidf_mat.shape[1]), dtype=np.float32)
    for idx in range(num_items):
        pid = idx_to_item[idx]
        row = texts.index.get_indexer([pid])[0]
        if row >= 0:
            item_tfidf[idx] = tfidf_mat[row].toarray()[0].astype(np.float32)
    item_tfidf_t = torch.from_numpy(item_tfidf)

    # Build TF-IDF for user bio+headline
    user_text_df = (
        interactions_df.groupby("user_id")[
            ["bio", "headline"]
        ].agg(lambda x: x.dropna().iloc[-1] if len(x.dropna()) > 0 else "").reset_index()
        if not interactions_df.empty else pd.DataFrame({"user_id": [], "bio": [], "headline": []})
    )
    user_text_df["user_text"] = (user_text_df["bio"].fillna("") + " " + user_text_df["headline"].fillna("")).str.strip()
    user_text_df = user_text_df.set_index("user_id")
    # Restrict to users in mapping
    if len(user_text_df) > 0:
        user_text_df = user_text_df[user_text_df.index.isin(list(user_to_idx.keys()))]
    try:
        tfidf_users = TfidfVectorizer(max_features=args.user_tfidf_dim, ngram_range=(1, 2), lowercase=True)
        u_docs = user_text_df["user_text"].values if len(user_text_df) > 0 else []
        u_mat = tfidf_users.fit_transform(u_docs)
    except ValueError:
        u_mat = None
    user_tfidf = np.zeros((num_users, u_mat.shape[1] if (u_mat is not None and u_mat.shape[1] > 0) else 0), dtype=np.float32)
    if u_mat is not None and u_mat.shape[1] > 0 and len(user_text_df) > 0:
        for u_id, u_idx in user_to_idx.items():
            try:
                row = user_text_df.index.get_loc(u_id)
            except KeyError:
                row = -1
            if row != -1:
                user_tfidf[u_idx] = u_mat[row].toarray()[0].astype(np.float32)
        user_tfidf_t = torch.from_numpy(user_tfidf)
        user_tfidf_dim = user_tfidf_t.shape[1]
    else:
        user_tfidf_t = None
        user_tfidf_dim = 0

    model = MultiTaskTwoTower(
        num_users,
        num_items,
        emb_dim=int(args.emb_dim),
        use_mlp=True,
        genre_dim=(genre_dim if item_genre_t is not None else 0),
        tfidf_dim=item_tfidf_t.shape[1],
        user_tfidf_dim=(user_tfidf_dim if user_tfidf_dim > 0 else 0),
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)

    print("Training (multitask: retrieval CE + rating MSE)...")
    epochs = int(args.epochs)
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        steps = 0
        for u_ids, i_ids, ratings in loader:
            u_ids = u_ids.to(device)
            i_ids = i_ids.to(device)
            ratings = ratings.to(device)

            # Gather batch item features
            g = item_genre_t[i_ids].to(device) if item_genre_t is not None else None
            t = item_tfidf_t[i_ids].to(device)
            u_t = user_tfidf_t[u_ids].to(device) if user_tfidf_t is not None else None
            logits, rating_pred = model(u_ids, i_ids, g, t, u_t)

            # Retrieval loss: in-batch softmax (each row target is its diagonal)
            target = torch.arange(logits.size(0), device=device)
            loss_retrieval = F.cross_entropy(logits, target)

            # Rating loss: MSE between predicted and actual rating for paired (u,i)
            loss_rating = F.mse_loss(rating_pred, ratings)

            # Weighted sum
            loss = 0.5 * loss_retrieval + 0.5 * loss_rating

            opt.zero_grad()
            loss.backward()
            opt.step()

            total_loss += float(loss.detach().cpu())
            steps += 1

        avg = total_loss / max(1, steps)
        rec10 = evaluate_recall_at_k(
            model,
            user_pos_train,
            test_pairs,
            num_items,
            k=10,
            device=device,
            item_genre_t=item_genre_t,
            item_tfidf_t=item_tfidf_t,
            user_tfidf_t=user_tfidf_t,
        )
        # Rating RMSE on a sample of test (fast estimate)
        model.eval()
        with torch.no_grad():
            test_ds = InteractionsDataset(test_df.sample(n=min(10000, len(test_df)), random_state=42), user_to_idx, item_to_idx)
            test_loader = DataLoader(test_ds, batch_size=2048, shuffle=False)
            se_sum, n_sum = 0.0, 0
            for u_ids, i_ids, ratings in test_loader:
                u_ids = u_ids.to(device)
                i_ids = i_ids.to(device)
                ratings = ratings.to(device)
                g = item_genre_t[i_ids].to(device) if item_genre_t is not None else None
                t = item_tfidf_t[i_ids].to(device)
                u_t = user_tfidf_t[u_ids].to(device) if user_tfidf_t is not None else None
                _, pred = model(u_ids, i_ids, g, t, u_t)
                se_sum += float(((pred - ratings) ** 2).sum().cpu())
                n_sum += ratings.numel()
            rmse = (se_sum / max(1, n_sum)) ** 0.5
        print(f"Epoch {epoch}: loss={avg:.4f}  Recall@10={rec10:.4f}  RMSE={rmse:.4f}")

    # Showcase recommendations and rating prediction for a sample user/item
    sample_user = next(iter(user_to_idx.values()))
    sample_item = next(iter(item_to_idx.values()))
    # Build candidate mask for source_id = 2 posts
    item_source_arr = np.zeros(num_items, dtype=np.int64)
    for idx, pid in idx_to_item.items():
        try:
            item_source_arr[idx] = int(items_df.loc[items_df.post_id == pid, "source_id"].iloc[0])
        except Exception:
            item_source_arr[idx] = 0
    model.eval()
    with torch.no_grad():
        # Precompute all item vectors
        all_item_ids = torch.arange(num_items, device=device)
        g_all = item_genre_t.to(device) if item_genre_t is not None else None
        t_all = item_tfidf_t.to(device)
        all_item_vecs = model.encode_items(all_item_ids, g_all, t_all)

        # Build recommendations for selected users
        idx_to_user = {v: k for k, v in user_to_idx.items()}
        if user_subset:
            users_to_recommend: List[int] = [user_to_idx[int(u)] for u in user_subset if int(u) in user_to_idx]
        elif int(args.random_users) > 0:
            users_to_recommend = list(user_to_idx.values())
        else:
            # Fallback: sample up to 50 users
            users_to_recommend = list(user_to_idx.values())

        out_rows: List[Tuple[int, int, str, float]] = []  # (rank, user_id, post_id, score)
        for u_idx in users_to_recommend:
            u_id_tensor = torch.tensor([u_idx], device=device)
            u_t = user_tfidf_t[u_id_tensor].to(device) if user_tfidf_t is not None else None
            u_vec = model.encode_users(u_id_tensor, u_t)
            scores = (all_item_vecs @ u_vec[0]).cpu().numpy()
            mask = (item_source_arr == 2)
            scores_filtered = scores.copy()
            scores_filtered[~mask] = -1e9
            k = int(args.topk)
            k = min(k, len(scores_filtered)-1) if len(scores_filtered) > 1 else 1
            topk = np.argpartition(-scores_filtered, kth=k)[:k]
            topk = topk[np.argsort(-scores_filtered[topk])]
            # Print top-10 to console
            print(f"User idx {u_idx} Top-10 candidate post_ids:", [idx_to_item[i] for i in topk[:10].tolist()])
            # Collect top-k for file output
            for rank, i_idx in enumerate(topk[:k], start=1):
                out_rows.append((rank, int(idx_to_user[u_idx]), idx_to_item[i_idx], float(scores_filtered[i_idx])))

        # Save recommendations to CSV
        import csv
        out_path = os.path.join(base_dir, "recs_user_subset.csv")
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["rank", "user_id", "post_id", "score"])  # user_id is raw id
            w.writerows(out_rows)
        print(f"Wrote recommendations for {len(users_to_recommend)} users to {out_path}")

        # Sample rating prediction
        g1 = item_genre_t[torch.tensor([sample_item], device=device)].to(device) if item_genre_t is not None else None
        t1 = item_tfidf_t[torch.tensor([sample_item], device=device)].to(device)
        _, pred_rating = model(torch.tensor([sample_user], device=device), torch.tensor([sample_item], device=device), g1, t1, u_t)
        print("Sample predicted rating:", float(pred_rating[0].cpu()))


if __name__ == "__main__":
    main()


