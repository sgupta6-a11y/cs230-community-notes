#!/usr/bin/env bash
# Final extra runs on one AWS GPU instance. Cost safety: the instance shuts itself down after 150 minutes.
# Usage (inside tmux):  bash run_aws.sh
set -u
sudo shutdown -h +150 "auto-shutdown for budget safety" || true
python3 -c "import torch; assert torch.cuda.is_available(), 'NO GPU'; print('GPU:', torch.cuda.get_device_name(0))" || exit 1
pip install -q transformers pyarrow pandas scikit-learn scipy
L="--cn_counts cn_counts/notes_counts.parquet --early_seq cn_counts/early_seq.npz"
# 1) data-scaling curve (1 seed): 5k and all 39,346 training posts (15k already run)
python3 train_final.py $L --max_train_posts 5000 --objectives prop_ce hybrid --seeds 0 --epochs 3 --tag scale5k --out results_aws.json
python3 train_final.py $L --objectives prop_ce hybrid --seeds 0 --epochs 3 --tag scaleall --out results_aws.json
# 2) RoBERTa seeds 1-2 (15k posts, same setting as seed 0)
python3 train_final.py $L --max_train_posts 15000 --model roberta-base --lr 2e-5 --objectives prop_ce hybrid --seeds 1 2 --epochs 3 --also_test --out results_aws.json
zip -q -r aws_results.zip results_aws.json preds
echo "DONE. Copy aws_results.zip back, then TERMINATE the instance."
