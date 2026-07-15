#!/bin/bash
# run_exp.sh NAME TOK_JSON [train args...]
# Trains with the given tokenizer + args, scores on dev, prints eval JSON.
set -e
NAME=$1; TOK=$2; shift 2
cd "$(dirname "$0")"
export TOKENIZER_JSON="$PWD/$TOK"
export OMP_NUM_THREADS=${THREADS:-8}
export PYTHONUNBUFFERED=1
python train.py --data ../data/train_corpus.txt --out exp/$NAME.pt "$@" \
    > exp/$NAME.train.log 2>&1
python evaluate.py --checkpoint exp/$NAME.pt --text_file ../data/dev_eval.txt \
    > exp/$NAME.eval.json 2>> exp/$NAME.train.log
echo -n "$NAME  "; cat exp/$NAME.eval.json
