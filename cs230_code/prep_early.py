"""Chronological rating sequences (first K ratings per note) for early-triage training/evaluation.
Large dataset:  python prep_early.py --cn_dir cn_counts            -> cn_counts/early_seq.npz
Birdwatch:      python prep_early.py --birdwatch_dir . --split split.csv -> early_seq_birdwatch.npz
Levels: 0=Helpful, 1=Somewhat, 2=Not helpful; -1 pads notes with fewer than K ratings.
Ordering uses the time of each rater's latest rating, matching how counts are deduplicated."""
import argparse, os, numpy as np, pandas as pd

LEVELS = ["HELPFUL", "SOMEWHAT_HELPFUL", "NOT_HELPFUL"]

def first_k(r, ids, K):
    r = r[r.noteId.isin(set(ids))].sort_values(["noteId", "createdAtMillis"], kind="stable")
    r = r.assign(rank=r.groupby("noteId").cumcount()); r = r[r["rank"] < K]
    pos = {n: i for i, n in enumerate(ids)}
    seq = np.full((len(ids), K), -1, dtype=np.int8)
    seq[r.noteId.map(pos).values, r["rank"].values] = r.level.values.astype(np.int8)
    return seq

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cn_dir"); ap.add_argument("--birdwatch_dir"); ap.add_argument("--split", default="split.csv")
    ap.add_argument("--K", type=int, default=10); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.cn_dir:
        import pyarrow.parquet as pq
        ids = pd.read_parquet(os.path.join(a.cn_dir, "notes_counts.parquet"), columns=["noteId"]).noteId.astype("int64").values
        r = pq.read_table(os.path.join(a.cn_dir, "ratings.parquet"), columns=["noteId", "createdAtMillis", "level"]).to_pandas()
        seq = first_k(r, ids, a.K); out = a.out or os.path.join(a.cn_dir, "early_seq.npz"); ids = ids.astype(str)
    else:
        sp = pd.read_csv(a.split, dtype=str); ids = sp.noteId.values
        r = pd.read_csv(os.path.join(a.birdwatch_dir, "ratings-00000.tsv"), sep="\t", dtype={"noteId": str})
        r = r[r.helpfulnessLevel.isin(LEVELS)].sort_values("createdAtMillis").drop_duplicates(["noteId", "participantId"], keep="last")
        r["level"] = r.helpfulnessLevel.map({l: i for i, l in enumerate(LEVELS)})
        seq = first_k(r, ids, a.K); out = a.out or "early_seq_birdwatch.npz"
    np.savez(out, noteId=np.asarray(ids).astype(str), seq=seq)
    print("saved", out, seq.shape, "notes with >=5 ratings in sequence:", int((seq[:, 4] >= 0).sum()))
