#!/bin/bash
cd "$(dirname "$0")"
OPT="--optimizer adamw --schedule cosine --min_lr 1e-4 --warmup 100 --wd 0.1 --clip 1.0"
# W2_batch32: isolate larger batch (more tokens/step, better coverage) — heavy
THREADS=6 ./run_exp.sh W2_batch32 toks/tok_1024.json $OPT --lr 2e-3 --batch 32 --block_size 128 &
# W2_batch16: medium batch
THREADS=4 ./run_exp.sh W2_batch16 toks/tok_1024.json $OPT --lr 2e-3 --batch 16 --block_size 128 &
# W2_tieL5: tie weights (frees 164k) + reinvest into a 5th layer (still <2M) — light
THREADS=3 ./run_exp.sh W2_tieL5 toks/tok_1024.json $OPT --lr 2e-3 --batch 8 --block_size 128 --tie_weights 1 --n_layer 5 &
# W2_init: scaled init (std 0.02 + residual 1/sqrt(2L)) — light
THREADS=3 ./run_exp.sh W2_init toks/tok_1024.json $OPT --lr 2e-3 --batch 8 --block_size 128 --init_std 0.02 --scale_residual 1 &
wait
echo "=== WAVE 2 DONE (champion 2.0564) ==="
for n in W2_batch32 W2_batch16 W2_tieL5 W2_init; do echo -n "$n  "; cat exp/$n.eval.json 2>/dev/null; echo; done
