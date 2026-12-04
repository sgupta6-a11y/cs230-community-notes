# Count-aware prediction of helpfulness and disagreement in Community Notes (CS230)

Data (not included): Birdwatch release of Saeed et al. (2022), https://github.com/mojsaeed/BirdWatch (MIT):
`notes-00000.tsv`, `ratings-00000.tsv`, `BW_EN_tweets.csv`. Put them in the working directory (or pass `--data_dir`).
CommunityNotes (Xing et al., 2026) is NOT redistributed here; request access via https://github.com/ruixing76/Helpfulness-FCExp
and point the code at your local copy.

| file | purpose |
|---|---|
| `split.csv` | canonical post-grouped 70/15/15 split (seed 230). Never regenerate. |
| `data.py` | dataset construction (3-level ratings, latest rating per rater, >=5 raters, English post text) |
| `metrics.py` | count log-likelihood, DM log-likelihood, proportion CE, disputed quartile, paired post-grouped bootstrap |
| `linear_models.py`, `cpu_experiments.py`, `analysis.py` | TF-IDF heads under each objective (CPU, ~1 min) |
| `train.py` | DistilBERT / RoBERTa runs (GPU); `--tiny_test` is an offline smoke test |
| `cpu_cn.py` | TF-IDF baselines and the early-triage test on the large dataset |
| `summarize.py` | seed means and bootstrap CIs from `results_gpu.json` + `preds/` |
| `build_cn_counts.py` | builds a large count dataset from the public Community Notes release + CommunityNotes post text (output contains licensed text: never commit) |
| `prep_early.py` | first-k rating sequences for early-triage training/evaluation |
| `train_final.py` | final-report runs: hybrid and triage objectives, alpha0 recalibration, triage evaluation, test evaluation, transfer (`--init_from`, `--calibrate`), CommunityNotes binary labels |
| `rater_groups.py` | rater-group DM experiment: rater factors from training ratings, group-split counts, shared vs. group-specific TF-IDF DM heads (CPU) |
| `summarize_final.py` | seed means and post-grouped bootstrap intervals for count, DM and triage log-likelihoods |
| `run_final.ipynb` | Colab notebook for all final-report runs |
| `run_colab.ipynb` | Colab notebook running the GPU suite and the dataset build |

CPU: `python cpu_experiments.py --data_dir . && python analysis.py .`
GPU: `python train.py --model distilbert-base-uncased --seeds 0 1 2` then `python summarize.py`.
The test split is only evaluated with `--eval_test` (final report).

## Data-use note
`cn_counts/`, `cn_data/`, `models/` and `preds/` must not be committed: the first two contain CommunityNotes text,
and prediction files contain post IDs, which the CommunityNotes license treats as data that could recover posts.
Only code, `split.csv`, and aggregate results (`results_*.json`, summaries) belong in the repository.
