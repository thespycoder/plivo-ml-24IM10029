#!/bin/bash
# Wave 3: batch / LR frontier. Base = champion W2_batch32 (BPE-1024, AdamW
# cosine wu100 clip1 wd0.1, L4 d160 block128 untied). Bigger batch lowers
# gradient noise, which should permit a higher peak LR (linear-scaling rule).
cd "$(dirname "$0")"
OPT="--optimizer adamw --schedule cosine --min_lr 1e-4 --warmup 100 --wd 0.1 --clip 1.0 --block_size 128"
# isolate: more batch at the current LR
THREADS=4 ./run_exp.sh W3_b48_lr2e3 toks/tok_1024.json $OPT --batch 48 --lr 2e-3 &
# isolate: higher LR at current batch
THREADS=4 ./run_exp.sh W3_b32_lr3e3 toks/tok_1024.json $OPT --batch 32 --lr 3e-3 &
# combine: bigger batch + higher LR
THREADS=4 ./run_exp.sh W3_b48_lr3e3 toks/tok_1024.json $OPT --batch 48 --lr 3e-3 &
# push batch further
THREADS=4 ./run_exp.sh W3_b64_lr3e3 toks/tok_1024.json $OPT --batch 64 --lr 3e-3 &
wait
echo "=== WAVE 3 DONE (champion 1.7439) ==="
for n in W3_b48_lr2e3 W3_b32_lr3e3 W3_b48_lr3e3 W3_b64_lr3e3; do echo -n "$n  "; cat exp/$n.eval.json 2>/dev/null; echo; done
