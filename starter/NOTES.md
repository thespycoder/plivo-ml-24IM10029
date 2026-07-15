# NOTES — best configuration (draft; final numbers pending last run)

<!-- ≤10 sentences. Finalized after the last accepted run. -->

1. The biggest lever was the tokenizer: a byte-level BPE (vocab ~1024) trained on
   the corpus packs ~2.8 bytes/token, so the fixed 128-token window holds ~3×
   more real text and the byte-denominator of bpb drops — with a Devanagari-aware
   pre-tokenizer so Hindi consonant+matra sequences actually merge.
2. The second-biggest lever was fixing the badly-undertrained optimizer: AdamW
   with linear warmup → cosine decay and gradient clipping let a ~10× higher peak
   LR (2e-3) converge inside the 2000-step cap.
3. The third was batch size: steps are capped but tokens/step are not, so a large
   batch (32+) turned 0.8 epochs into ~3 epochs, cutting gradient variance for
   free and giving the largest single bpb drop after the tokenizer.
4. Weight tying, a 5th layer, and small-std scaled init all *hurt* under this
   step budget — extra parameters simply undertrain in 2000 steps, so the compact
   4-layer/d160 net that converges fully beats a bigger one that doesn't.
5. Net result: dev bpb __FINAL_BPB__ vs the 2.3718 byte-tokenizer baseline
   (__DELTA_PCT__ lower), at __NPARAMS__ params (< 2M) and exactly 2000 steps.
