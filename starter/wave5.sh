#!/bin/bash
# Wave 5: push the batch/LR frontier past the champion (b48 lr3e-3, 1.6926).
# Trend so far is monotone in both batch and LR — find where it turns over.
cd "$(dirname "$0")"
OPT="--optimizer adamw --schedule cosine --min_lr 1e-4 --warmup 100 --wd 0.1 --clip 1.0 --block_size 128"
THREADS=4 ./run_exp.sh W5_b48_lr4e3 toks/tok_1024.json $OPT --batch 48 --lr 4e-3 &
THREADS=4 ./run_exp.sh W5_b64_lr3e3 toks/tok_1024.json $OPT --batch 64 --lr 3e-3 &
THREADS=4 ./run_exp.sh W5_b64_lr4e3 toks/tok_1024.json $OPT --batch 64 --lr 4e-3 &
wait
echo "=== WAVE 5 DONE (champion 1.6926) ==="
for n in W5_b48_lr4e3 W5_b64_lr3e3 W5_b64_lr4e3; do echo -n "$n  "; cat exp/$n.eval.json 2>/dev/null; echo; done
