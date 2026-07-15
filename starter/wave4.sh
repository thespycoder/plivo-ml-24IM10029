#!/bin/bash
# Wave 4: context length + vocab + positional encoding, layered on the wave-3
# batch/LR winner. Run 2 heavy jobs at a time (8 threads each) to avoid the
# throughput collapse from 4-way contention seen in wave 3.
# Caller sets BATCH and LR (the wave-3 winner).
cd "$(dirname "$0")"
BATCH=${BATCH:-32}
LR=${LR:-2e-3}
OPT="--optimizer adamw --schedule cosine --min_lr 1e-4 --warmup 100 --wd 0.1 --clip 1.0 --batch $BATCH --lr $LR"

# Pair A
THREADS=8 ./run_exp.sh W4_block256 toks/tok_1024.json $OPT --block_size 256 &
THREADS=8 ./run_exp.sh W4_vocab2048 toks/tok_2048.json $OPT --block_size 128 &
wait
# Pair B
THREADS=8 ./run_exp.sh W4_rope toks/tok_1024.json $OPT --block_size 128 --pos_type rope &
THREADS=8 ./run_exp.sh W4_block192 toks/tok_1024.json $OPT --block_size 192 &
wait
echo "=== WAVE 4 DONE ==="
for n in W4_block256 W4_vocab2048 W4_rope W4_block192; do echo -n "$n  "; cat exp/$n.eval.json 2>/dev/null; echo; done
