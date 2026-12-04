"""Build the Birdwatch count dataset and the canonical post-grouped split.

Filters (as in the proposal): three-level ratings only (helpfulnessLevel set),
each rater's latest rating per note, >=5 distinct raters, non-empty English post text.
"""
import html, re, argparse, os
import numpy as np, pandas as pd

LEVELS = ["HELPFUL", "SOMEWHAT_HELPFUL", "NOT_HELPFUL"]
URL = re.compile(r"https?://\S+")

def clean(s):
    s = html.unescape(str(s))
    s = URL.sub(" [URL] ", s)
    return re.sub(r"\s+", " ", s).strip()

def build(data_dir, min_raters=5):
    notes = pd.read_csv(os.path.join(data_dir, "notes-00000.tsv"), sep="\t",
                        dtype={"noteId": str, "tweetId": str})
    r = pd.read_csv(os.path.join(data_dir, "ratings-00000.tsv"), sep="\t", dtype={"noteId": str})
    tw = pd.read_csv(os.path.join(data_dir, "BW_EN_tweets.csv"), dtype={"tweetId": str})
    tw = tw[tw.full_text.notna() & (tw.full_text.astype(str).str.strip() != "")]
    tw = tw.drop_duplicates("tweetId")
    r = r[r.helpfulnessLevel.isin(LEVELS)]
    r = r.sort_values("createdAtMillis").drop_duplicates(["noteId", "participantId"], keep="last")
    counts = (r.groupby(["noteId", "helpfulnessLevel"]).size().unstack(fill_value=0)
                .reindex(columns=LEVELS, fill_value=0))
    counts.columns = ["n_helpful", "n_somewhat", "n_not"]
    counts = counts[counts.sum(axis=1) >= min_raters]
    df = notes[["noteId", "tweetId", "summary", "createdAtMillis"]].merge(counts, left_on="noteId", right_index=True)
    df = df.merge(tw[["tweetId", "full_text"]], on="tweetId")
    df["post"] = df.full_text.map(clean)
    df["note"] = df.summary.fillna("").map(clean)
    return df.drop(columns=["full_text", "summary"]).reset_index(drop=True)

def make_split(df, seed=230, frac=(0.70, 0.15, 0.15)):
    posts = np.array(sorted(df.tweetId.unique()))
    rng = np.random.default_rng(seed)
    rng.shuffle(posts)
    a = int(round(frac[0] * len(posts))); b = a + int(round(frac[1] * len(posts)))
    lab = {p: "train" for p in posts[:a]} | {p: "val" for p in posts[a:b]} | {p: "test" for p in posts[b:]}
    return df.assign(split=df.tweetId.map(lab))

def load(data_dir, split_csv):
    """Rebuild the dataset and attach the frozen split (the split file is canonical)."""
    df = build(data_dir)
    sp = pd.read_csv(split_csv, dtype={"noteId": str, "tweetId": str})
    df = df.merge(sp[["noteId", "split"]], on="noteId", how="inner")
    assert len(df) == len(sp), "dataset does not match split.csv"
    return df

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", default=".")
    ap.add_argument("--out", default="split.csv")
    a = ap.parse_args()
    df = make_split(build(a.data_dir))
    df[["noteId", "tweetId", "split"]].to_csv(a.out, index=False)
    print(df.groupby("split").agg(notes=("noteId", "size"), posts=("tweetId", "nunique")))

def load_cn_counts(path):
    """Large dataset built by build_cn_counts.py (public Community Notes counts + CommunityNotes post text).
    Uses CommunityNotes' own post-level train/val/test split."""
    df = pd.read_parquet(path)
    df["noteId"] = df.noteId.astype(str); df["tweetId"] = df.tweetId.astype(str)
    for c in ["n_helpful", "n_somewhat", "n_not"]: df[c] = df[c].astype(int)
    return df.reset_index(drop=True)
