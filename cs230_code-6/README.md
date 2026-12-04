# Count-Aware Prediction of Helpfulness and Disagreement in Community Notes

Code for the CS230 (Stanford, Autumn 2026) final project by Simran Gupta and Lauren Park.

A transformer encoder reads a (post, note) pair and outputs Dirichlet parameters over the three Community Notes
ratings (Helpful, Somewhat Helpful, Not Helpful). We train it with the Dirichlet-multinomial likelihood of the raw
rating counts and compare against proportion, count-weighted, and majority-label cross-entropy, a hybrid objective,
and an end-to-end early-triage objective. A rater-group model tests whether disagreement is explained by groups of
raters along the platform's bridging axis.

## Data

The datasets are not redistributed in this repository.

| Dataset | Source | Files expected in the repository root |
|---|---|---|
| Birdwatch (2021) | Saeed et al. (CIKM 2022), https://github.com/mojsaeed/BirdWatch (MIT) | `notes-00000.tsv`, `ratings-00000.tsv`, `BW_EN_tweets.csv` |
| CommunityNotes | Xing et al. (EACL Findings 2026); request access at https://github.com/ruixing76/Helpfulness-FCExp | `cn_data/dataset_en_{train,val,test}.jsonl` |
| Community Notes public data | https://communitynotes.x.com/guide/en/under-the-hood/download-data | downloaded by `build_cn_counts.py` |

`split.csv` is the fixed post-grouped train/validation/test split of the Birdwatch benchmark. The large dataset uses
CommunityNotes' own post-level split. Do not commit `cn_data/`, `cn_counts/`, `preds/`, or `models/`: they contain
licensed text or post IDs (see `.gitignore`).

## Setup

```
pip install -r requirements.txt
```

Transformer experiments need a GPU (we used a single NVIDIA T4). TF-IDF and rater-group experiments run on a CPU.

## Reproducing the results

1. **Birdwatch dataset and TF-IDF baselines:** `python cpu_experiments.py --data_dir .` and `python analysis.py .`
2. **Large dataset:** `python build_cn_counts.py --cn_dir cn_data --exclude_split split.csv --out_dir cn_counts`,
   then `python prep_early.py --cn_dir cn_counts` and `python prep_early.py --birdwatch_dir . --split split.csv`.
3. **Transformer experiments:** the notebooks in `notebooks/` contain every command, in order:
   `01_birdwatch_and_data.ipynb`, `02_main_experiments.ipynb`, `03_supplementary.ipynb`.
4. **Rater groups:** `python rater_groups.py --cn_dir cn_counts`
5. **Tables and figures:** `python summarize_final.py results_final.json [--split test]` and `python fig_final.py`

Model selection uses an inner dev set of 15% of training posts; the test split is evaluated only with `--also_test`.

## Repository structure

| File | Purpose |
|---|---|
| `data.py` | Birdwatch filtering (three-level ratings, latest rating per rater, at least 5 raters) and data loaders |
| `build_cn_counts.py` | Large dataset: joins public Community Notes counts with CommunityNotes post text (memory-light, resumable) |
| `prep_early.py` | First-k rating sequences for early triage |
| `metrics.py` | Count and Dirichlet-multinomial log-likelihoods, disputed-note slice, post-grouped paired bootstrap |
| `linear_models.py`, `cpu_experiments.py`, `cpu_cn.py`, `analysis.py` | TF-IDF heads under each objective, early-triage evaluation |
| `train.py` | Birdwatch transformer experiments |
| `train_final.py` | All final experiments: hybrid and triage objectives, alpha0 recalibration, triage and test evaluation, transfer, multi-task pretraining |
| `rater_groups.py` | Rater factorization, group-split counts, shared vs. group-specific Dirichlet-multinomial heads |
| `summarize.py`, `summarize_final.py`, `fig_final.py` | Seed means, bootstrap intervals, figures |
| `results_*.json` | Aggregate results reported in the paper (no text or post IDs) |
