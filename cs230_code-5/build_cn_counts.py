"""Build a large rating-count dataset: public Community Notes release (notes + ratings)
joined by tweetId to CommunityNotes (Xing et al., 2026) post text.

Run on Colab (needs ~10 GB free disk; ratings are processed one shard at a time and deleted):
  python build_cn_counts.py --cn_dir /path/to/communitynotes --exclude_split split.csv --out_dir cn_counts

Public data: https://ton.twimg.com/birdwatch-public-data/YYYY/MM/DD/{notes,noteRatings}/<stem>-NNNNN.zip
(daily cumulative snapshots, kept for about a week). The script finds the latest available date.
Outputs (do NOT commit; they contain CommunityNotes post text):
  notes_counts.parquet  one row per note: post, note, counts, author fields, split
  ratings.parquet       filtered individual ratings (noteId, hashed raterId, time, level 0=H 1=S 2=N)
                        for early-triage / rater-group experiments
  parts/                per-shard intermediate files; rerunning the same command resumes from them
"""
import argparse, datetime as dt, json, os, subprocess, glob
import numpy as np, pandas as pd
from data import clean

LEVELS = ["HELPFUL", "SOMEWHAT_HELPFUL", "NOT_HELPFUL"]
BASE = "https://ton.twimg.com/birdwatch-public-data/{date}/{ds}/{stem}-{i:05d}.zip"

def exists(url):
    return subprocess.run(["curl", "-sfI", url], capture_output=True).returncode == 0

def latest_date(max_back=10):
    d = dt.date.today()
    for _ in range(max_back):
        if exists(BASE.format(date=d.strftime("%Y/%m/%d"), ds="notes", stem="notes", i=0)):
            return d.strftime("%Y/%m/%d")
        d -= dt.timedelta(days=1)
    raise SystemExit("No snapshot found in the last %d days" % max_back)

def shards(date, ds, stem, local_dir, tmp_dir="/tmp", skip=lambda i: False):
    """Yields (index, local path). Shards for which skip(i) is True are not downloaded."""
    if local_dir:   # testing / pre-downloaded files
        files = sorted(glob.glob(os.path.join(local_dir, f"{stem}-*.zip")) + glob.glob(os.path.join(local_dir, f"{stem}-*.tsv")))
        for i, f in enumerate(files):
            if not skip(i): yield i, f
        return
    i = 0
    while True:
        url = BASE.format(date=date, ds=ds, stem=stem, i=i)
        if not exists(url): return
        if skip(i):
            print("already processed, skipping", url, flush=True); i += 1; continue
        path = os.path.join(tmp_dir, f"_tmp_{stem}-{i:05d}.zip")
        print("downloading", url, flush=True)
        subprocess.run(["curl", "-sf", "-o", path, url], check=True)
        yield i, path
        os.remove(path); i += 1

def col(cols, *names):
    for n in names:
        if n in cols: return n
    raise KeyError(f"none of {names} in {list(cols)[:30]}")

def load_cn(cn_dir):
    rows = []
    for split in ["train", "val", "test"]:
        for line in open(os.path.join(cn_dir, f"dataset_en_{split}.jsonl")):
            r = json.loads(line)
            rows.append({"tweetId": str(r["tweetId"]), "post": clean(r["claim"]), "split": split})
    cn = pd.DataFrame(rows)
    dup = cn.tweetId.duplicated(keep=False) & (cn.groupby("tweetId").split.transform("nunique") > 1)
    return cn[~dup].drop_duplicates("tweetId")

LEVEL_CODE = {l: i for i, l in enumerate(LEVELS)}

def main(a):
    """Memory-light: ratings are reduced to integer columns shard by shard and saved as parts,
    so a crash or disconnect can resume from the last finished shard."""
    cn = load_cn(a.cn_dir)
    if a.exclude_split:
        bw = set(pd.read_csv(a.exclude_split, dtype=str).tweetId)
        print(f"excluding {cn.tweetId.isin(bw).sum()} posts that are in the Birdwatch dataset")
        cn = cn[~cn.tweetId.isin(bw)]
    tweets = set(cn.tweetId)
    date = None if a.local_dir else (a.date or latest_date())
    print("snapshot:", date or a.local_dir, "| CommunityNotes posts:", len(cn))
    parts = os.path.join(a.out_dir, "parts"); os.makedirs(parts, exist_ok=True)
    meta = os.path.join(parts, "snapshot.txt")
    if os.path.exists(meta) and open(meta).read().strip() != str(date or a.local_dir):
        raise SystemExit(f"{parts} holds a different snapshot ({open(meta).read().strip()}); use a new --out_dir")
    open(meta, "w").write(str(date or a.local_dir))
    notes_path = os.path.join(parts, "notes.parquet")
    if os.path.exists(notes_path):
        notes = pd.read_parquet(notes_path); print("notes already processed")
    else:
        notes = []
        for _, path in shards(date, "notes", "notes", a.local_dir, a.tmp_dir):
            for ch in pd.read_csv(path, sep="\t", dtype=str, chunksize=500_000, on_bad_lines="skip"):
                notes.append(ch[ch.tweetId.isin(tweets)])
        notes = pd.concat(notes).drop_duplicates("noteId")
        notes.to_parquet(notes_path, index=False)
    note_ids = set(notes.noteId)
    print("matching notes:", len(notes), flush=True)
    part = lambda i: os.path.join(parts, f"ratings-{i:05d}.parquet")
    for i, path in shards(date, "noteRatings", "ratings", a.local_dir, a.tmp_dir, skip=lambda i: os.path.exists(part(i))):
        head = pd.read_csv(path, sep="\t", nrows=0).columns
        rid = col(head, "raterParticipantId", "participantId")
        out = []
        for ch in pd.read_csv(path, sep="\t", dtype=str, usecols=["noteId", rid, "createdAtMillis", "helpfulnessLevel"],
                              chunksize=2_000_000):
            ch = ch[ch.noteId.isin(note_ids) & ch.helpfulnessLevel.isin(LEVELS)]
            out.append(pd.DataFrame({
                "noteId": ch.noteId.astype("int64").values,
                "raterId": pd.util.hash_pandas_object(ch[rid], index=False).values,   # 64-bit hash of rater id
                "createdAtMillis": ch.createdAtMillis.astype("int64").values,
                "level": ch.helpfulnessLevel.map(LEVEL_CODE).astype("int8").values}))
        pd.concat(out).to_parquet(part(i) + ".tmp", index=False); os.replace(part(i) + ".tmp", part(i))
        print(f"  shard {i}: kept {sum(map(len, out)):,} ratings", flush=True)
    r = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(os.path.join(parts, "ratings-*.parquet")))])
    r = r.sort_values("createdAtMillis", kind="stable").drop_duplicates(["noteId", "raterId"], keep="last")
    r.to_parquet(os.path.join(a.out_dir, "ratings.parquet"), index=False)
    cnt = r.groupby(["noteId", "level"]).size().unstack(fill_value=0).reindex(columns=[0, 1, 2], fill_value=0)
    cnt.columns = ["n_helpful", "n_somewhat", "n_not"]
    cnt = cnt[cnt.sum(axis=1) >= a.min_raters]
    del r
    notes["noteId_int"] = notes.noteId.astype("int64")
    df = notes.merge(cnt, left_on="noteId_int", right_index=True).drop(columns=["noteId_int"]).merge(cn, on="tweetId")
    df["note"] = df.summary.fillna("").map(clean)
    df = df.drop(columns=["summary"])
    df.to_parquet(os.path.join(a.out_dir, "notes_counts.parquet"), index=False)
    if df.empty: raise SystemExit("No notes with enough ratings matched; check the snapshot date and --cn_dir.")
    C = df[["n_helpful", "n_somewhat", "n_not"]].values; N = C.sum(1)
    print(df.groupby("split").agg(notes=("noteId", "size"), posts=("tweetId", "nunique")))
    print(f"ratings: {N.sum():,}  raters/note median {np.median(N):.0f}  shares {np.round(C.sum(0)/N.sum(), 3)}")
    print("snapshot date:", date or a.local_dir)
    print("Saved to", a.out_dir, "(contains CommunityNotes text: keep it out of your repo)")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cn_dir", required=True); ap.add_argument("--exclude_split", default=None)
    ap.add_argument("--out_dir", default="cn_counts"); ap.add_argument("--date", default=None, help="YYYY/MM/DD")
    ap.add_argument("--min_raters", type=int, default=5); ap.add_argument("--tmp_dir", default="/content" if os.path.isdir("/content") else "/tmp"); ap.add_argument("--local_dir", default=None)
    main(ap.parse_args())
