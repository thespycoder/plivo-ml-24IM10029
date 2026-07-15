# RUNLOG — 2,000-step LLM speedrun

Metric: **bits-per-byte (bpb)** on `../data/dev_eval.txt`, lower is better.
Scored with the unmodified command:
`python evaluate.py --checkpoint <ckpt> --text_file ../data/dev_eval.txt`.
Every bpb below is a real `evaluate.py` run. Fixed seed 1337. Hard caps
(≤2000 steps, ≤2,000,000 params) asserted in `train.py` on every run.

Corpus: 7,318,592 bytes, ~86% ASCII / ~14% Devanagari by char (Devanagari is
3 UTF-8 bytes/char, so a much larger share of a byte-tokenizer's sequence
length). Dev set is ~20% Devanagari, so Hindi compression matters on the score.

Champion = lowest dev bpb so far; any run that does not beat-or-tie it is reverted.

| Run | Change (one thing) | params | dev bpb | Δ vs champ | verdict |
|-----|--------------------|-------:|--------:|-----------:|---------|
| R0  | Baseline: byte tokenizer (vocab 256), Adam const 3e-4, batch 8, block 128, LN, untied, init 0.05 | 1,339,840 | **2.3718** | — | champion |
| R1  | Tokenizer only: raw-byte → **byte-level BPE, vocab 1024** (everything else identical to R0) | 1,585,600 | **2.1324** | −0.2394 | ✅ champion |
| R2  | Weight tying (head = tok_emb), old optimizer, else = R1 | 1,421,760 | 2.1421 | +0.0097 | ❌ reverted (but frees 164k params) |
| R3a | Optimizer bundle: AdamW + cosine + warmup 100 + clip 1.0 + wd 0.1, **lr 1e-3** | 1,585,600 | 2.0835 | −0.0489 | (superseded) |
| R3b | Same bundle, **lr 2e-3** | 1,585,600 | **2.0564** | −0.0760 | ✅ champion |
| R3c | Same bundle, **lr 3e-3** | 1,585,600 | 2.0975 | −0.0349 | ❌ (too hot) |
| W2a | Batch 8 → **16** (else = R3b) | 1,585,600 | 1.8406 | −0.2158 | (superseded) |
| W2b | Batch 8 → **32** | 1,585,600 | **1.7439** | −0.3125 | ✅ champion |
| W2c | Tie + reinvest into 5th layer (L5), batch 8 | 1,731,040 | 2.1503 | +0.0939 | ❌ reverted |
| W2d | Scaled init (std 0.02 + residual 1/√(2L)), batch 8 | 1,585,600 | 2.0721 | +0.0157 | ❌ reverted |
| W3a | Batch 32 → **48** (lr 2e-3) | 1,585,600 | 1.7103 | −0.0336 | (superseded) |
| W3b | Batch 32, lr 2e-3 → **3e-3** | 1,585,600 | 1.7244 | −0.0195 | (superseded) |
| W3c | Batch **48** + lr **3e-3** (both) | 1,585,600 | **1.6926** | −0.0513 | ✅ champion |
| W3d | Batch 64 + lr 3e-3 | — | (killed) | — | ⏱ killed to free CPU; re-run in wave 5 |

---

## R0 — baseline (champion #0)
- **Hypothesis:** establish the starting point.
- **Config:** byte tokenizer; 4 layers, 4 heads, d=160, block=128; Adam,
  constant lr=3e-4, no warmup/decay/clip/weight-decay; batch=8; 2000 steps.
- **Result:** train final loss ≈1.73; **dev bpb = 2.3718**, 1,339,840 params.
- **Conclusion:** champion #0. The obvious weaknesses to attack, in priority
  order: (1) byte tokenizer triples Hindi sequence length — a BPE tokenizer is
  the biggest lever; (2) untied head wastes V·d params; (3) constant LR with no
  warmup/decay leaves convergence on the table; (4) tiny batch (8) → noisy
  gradients and poor corpus coverage in 2000 steps.

## R1 — byte-level BPE tokenizer (champion #1)
- **Hypothesis:** a BPE tokenizer trained on the corpus packs ~2.9 bytes/token
  (vs 1.0 for raw bytes), tripling+ the real context in the same 128-token
  window and cutting the byte-denominator of bpb. Devanagari benefits most.
- **What changed (only this):** tokenizer raw-byte → GPT-2-style byte-level BPE,
  vocab 1024. Word-split regex explicitly includes the Devanagari block
  U+0900–U+097F so a consonant + its matra stay in one pre-token and can merge.
  256 base byte tokens kept → lossless byte fallback (round-trip verified by
  evaluate.py). Model/optimizer identical to R0 (Adam const 3e-4, batch 8).
- **Result:** dev **bpb 2.3718 → 2.1324** (−0.2394). Corpus 2.805 bytes/token;
  dev tokens 159k → 55k. 1,585,600 params (< 2M).
- **Conclusion:** accept — biggest single lever, as predicted. Train loss is
  still 4.04 and dropping steeply at step 2000: with the higher per-token
  entropy of a 1024-vocab, the constant-LR baseline optimizer badly undertrains
  the model. The optimizer schedule is the next big lever.

## R2 — weight tying alone (reverted)
- **Hypothesis:** tie the output head to the token embedding — frees V·d =
  164k params and regularizes the softmax; expected ≤ neutral on bpb by itself,
  valuable because the freed params can be reinvested into depth/width.
- **What changed (only this):** `tie_weights=1`, old baseline optimizer.
- **Result:** dev **2.1324 → 2.1421** (+0.0097), params 1.586M → 1.422M.
- **Conclusion:** revert as a standalone change (marginally worse, within noise
  band but not an improvement). Keep the *idea*: tying is a param-budget tool —
  re-tested later with the freed budget spent on a 5th layer (wave 2).

## R3 — optimizer schedule bundle + LR sweep (champion #2)
- **Hypothesis:** the constant 3e-4 Adam badly undertrains (R1 loss still 4.04,
  descending). AdamW with linear warmup → cosine decay, decoupled weight decay
  on matmuls only, and grad clipping should let a much higher peak LR converge
  inside 2000 steps. Sweep peak LR ∈ {1e-3, 2e-3, 3e-3}.
- **What changed (one logical lever = "the optimizer"):** Adam→AdamW(0.9,0.95),
  constant→cosine, warmup 100, clip 1.0, wd 0.1 (matmuls only), peak LR swept.
- **Result:** lr 1e-3 → 2.0835; **lr 2e-3 → 2.0564 (best)**; lr 3e-3 → 2.0975.
- **Conclusion:** accept lr 2e-3 as champion #2 (−0.0760 vs R1). Clear interior
  optimum: 1e-3 underuses the budget, 3e-3 is too hot (early loss spikes). Train
  loss ~3.9 and still falling → model remains undertrained: attack coverage next
  (bigger batch = more tokens/step) and reinvest freed params into depth.

## Wave 2 — batch size, depth reallocation, scaled init (champion #3)
- **Hypothesis:** the model is undertrained (0.8 epochs at batch 8). Steps are
  capped but tokens/step are NOT — a bigger batch raises corpus coverage and
  cuts gradient variance for free (only wall-clock cost, which is not graded).
  Also test (a) reinvesting tying's freed params into a 5th layer, (b) scaled init.
- **Runs (each one change vs champion #2):**
  - batch 8→16: **1.8406** (−0.2158). batch 8→32: **1.7439** (−0.3125).
  - tie + L5 (depth reallocation): 2.1503 (**+0.0939, worse**).
  - scaled init (std 0.02, residual 1/√(2L)): 2.0721 (**+0.0157, worse**).
- **Result:** **batch 32 → dev bpb 1.7439**, the single biggest optimizer win.
  batch 32 sees ~3.1 epochs vs 0.8 at batch 8; train loss fell 3.9 → 2.94.
- **Conclusion:** accept batch 32 as champion #3. **Reject** depth-via-tying — a
  5th layer at only 2000 steps *undertrains* (more params to fit, same steps,
  and tying the softmax compounds it); the flat 4-layer net converges better
  under this step budget. **Reject** scaled init here — the small std 0.02 slows
  early learning with no offsetting stability gain at this depth. Next: push the
  batch/LR frontier (bigger batch tolerates higher LR) before touching context.

## Wave 3 — batch × LR frontier (champion #4)
- **Hypothesis:** a bigger batch lowers gradient noise, which should make a
  *higher* peak LR safe (linear-scaling intuition). Note lr 3e-3 **lost** at
  batch 8 (R3c, 2.0975) — the prediction is that the same LR now **wins** once
  the batch is large. A 2×2 probe: batch ∈ {32, 48} × lr ∈ {2e-3, 3e-3}.
- **Result:** b32/lr2e-3 1.7439 (champion #3) → b32/lr3e-3 **1.7244**;
  b48/lr2e-3 **1.7103**; **b48/lr3e-3 1.6926** (best).
- **Conclusion:** accept b48 + lr3e-3 as champion #4 (−0.0513). The hypothesis
  is confirmed and it is the interesting result of the run: **the optimal LR is
  a function of batch size, not a constant.** 3e-3 was actively harmful at
  batch 8 (+0.04 vs 2e-3) and is the best setting at batch 48 (−0.018 vs 2e-3).
  The two levers are not independent — tuning LR once and freezing it would have
  left this on the table. Trend is still monotone in both, so wave 5 pushes to
  batch 64 / lr 4e-3 to find where it turns over.
- **Note:** a batch-64 run was launched here but killed mid-flight to free CPU
  (4-way contention had collapsed throughput); it is re-run cleanly in wave 5.
