#!/bin/bash
cd "$(dirname "$0")"
THREADS=4 ./run_exp.sh R2_tie toks/tok_1024.json \
  --optimizer adam --schedule constant --lr 3e-4 --batch 8 --block_size 128 --tie_weights 1 &
THREADS=4 ./run_exp.sh R3_opt_lr1e3 toks/tok_1024.json \
  --optimizer adamw --schedule cosine --lr 1e-3 --min_lr 1e-4 --warmup 100 --wd 0.1 --clip 1.0 --batch 8 --block_size 128 &
THREADS=4 ./run_exp.sh R3_opt_lr2e3 toks/tok_1024.json \
  --optimizer adamw --schedule cosine --lr 2e-3 --min_lr 1e-4 --warmup 100 --wd 0.1 --clip 1.0 --batch 8 --block_size 128 &
THREADS=4 ./run_exp.sh R3_opt_lr3e3 toks/tok_1024.json \
  --optimizer adamw --schedule cosine --lr 3e-3 --min_lr 1e-4 --warmup 150 --wd 0.1 --clip 1.0 --batch 8 --block_size 128 &
wait
echo "=== WAVE 1 DONE ==="
for n in R2_tie R3_opt_lr1e3 R3_opt_lr2e3 R3_opt_lr3e3; do echo -n "$n  "; cat exp/$n.eval.json; echo; done
