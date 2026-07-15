"""Byte-level BPE tokenizer, trained ONLY on train_corpus.txt.

Design goals (see assignment):
  * LOSSLESS: decode(encode(text)) == text, exactly, for arbitrary UTF-8.
    Guaranteed because the 256 raw bytes are always base tokens (byte
    fallback) and every merge is purely concatenative.
  * Short sequences on Devanagari. A byte tokenizer spends 3 tokens per
    Hindi character; BPE packs common consonant+matra syllables and whole
    words into single tokens, so the fixed context window holds much more
    real text. bpb = bits/token / bytes/token -> we attack bytes/token.

Interface kept intact:
  load() -> object with .encode(str)->list[int], .decode(list[int])->str,
  .vocab_size. load() takes no required args and reads its data file
  relative to __file__, so grading (cwd = submission folder) still works.
"""
import json
import os
import re

# Pre-tokenization split. Word class explicitly includes the Devanagari
# block U+0900-U+097F so a consonant and its following matra/virama stay in
# one pre-token and BPE can merge them. Everything is covered by exactly one
# alternative, so the concatenation of matches reproduces the input (lossless
# split, asserted at train time).
_PAT = r" ?[0-9A-Za-z_ऀ-ॿ]+| ?[^\s0-9A-Za-z_ऀ-ॿ]+|\s+"
_TOKENIZER_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                               "tokenizer.json")


class BPETokenizer:
    def __init__(self, merges, pattern=_PAT):
        # merges: list of [a, b] parent pairs, in learned order.
        self.pat = re.compile(pattern)
        self.merges = [tuple(m) for m in merges]
        # (a, b) -> new_id
        self.merge_result = {}
        # (a, b) -> rank (application order; lower = merge earlier)
        self.ranks = {}
        # id -> bytes expansion, for decode
        self.id_to_bytes = [bytes([i]) for i in range(256)]
        nid = 256
        for rank, (a, b) in enumerate(self.merges):
            self.merge_result[(a, b)] = nid
            self.ranks[(a, b)] = rank
            self.id_to_bytes.append(self.id_to_bytes[a] + self.id_to_bytes[b])
            nid += 1
        self.vocab_size = nid
        self._cache = {}

    def _encode_chunk(self, bts):
        """bts: a bytes pre-token -> list of token ids (greedy BPE)."""
        cached = self._cache.get(bts)
        if cached is not None:
            return cached
        word = list(bts)  # ids 0..255
        if len(word) >= 2:
            ranks = self.ranks
            while True:
                best_rank = None
                best_i = -1
                for i in range(len(word) - 1):
                    r = ranks.get((word[i], word[i + 1]))
                    if r is not None and (best_rank is None or r < best_rank):
                        best_rank = r
                        best_i = i
                if best_i < 0:
                    break
                pair = (word[best_i], word[best_i + 1])
                word[best_i:best_i + 2] = [self.merge_result[pair]]
        self._cache[bts] = word
        return word

    def encode(self, text):
        ids = []
        for chunk in self.pat.findall(text):
            ids.extend(self._encode_chunk(chunk.encode("utf-8")))
        return ids

    def decode(self, ids):
        parts = self.id_to_bytes
        return b"".join(parts[i] for i in ids).decode("utf-8", errors="replace")

    def save(self, path=_TOKENIZER_FILE):
        with open(path, "w") as f:
            json.dump({"type": "bpe", "pattern": self.pat.pattern,
                       "merges": [list(m) for m in self.merges]}, f)


# ---- byte fallback (used if no trained tokenizer file is present) ----
class ByteTokenizer:
    vocab_size = 256

    def encode(self, text):
        return list(text.encode("utf-8"))

    def decode(self, ids):
        return bytes(ids).decode("utf-8", errors="replace")


def load(path=None):
    """Return the tokenizer used by train.py / evaluate.py (no required args).

    Resolution order: explicit path arg > $TOKENIZER_JSON (lets parallel
    experiments each point at their own file) > tokenizer.json beside this
    module. Falls back to the raw-byte tokenizer if none exists.
    """
    path = path or os.environ.get("TOKENIZER_JSON") or _TOKENIZER_FILE
    if os.path.exists(path):
        with open(path) as f:
            d = json.load(f)
        if d.get("type") == "bpe":
            return BPETokenizer(d["merges"], d.get("pattern", _PAT))
    return ByteTokenizer()


# ------------------------- training -------------------------
def train_bpe(text, vocab_size, pattern=_PAT, verbose=True):
    """Train byte-level BPE. Returns a BPETokenizer. Pure-Python incremental
    trainer with a lazy heap over pair counts (fast on ~85k unique words)."""
    import collections
    import heapq

    pat = re.compile(pattern)
    pieces = pat.findall(text)
    assert "".join(pieces) == text, "pre-tokenization is not lossless"
    freq = collections.Counter(pieces)

    words = []      # list of list[int]
    counts = []     # parallel counts
    for w, c in freq.items():
        words.append(list(w.encode("utf-8")))
        counts.append(c)

    pair_stats = collections.defaultdict(int)   # pair -> weighted count
    pair_where = collections.defaultdict(set)   # pair -> set of word idx
    for i, w in enumerate(words):
        c = counts[i]
        for p in zip(w, w[1:]):
            pair_stats[p] += c
            pair_where[p].add(i)

    heap = [(-v, p) for p, v in pair_stats.items()]
    heapq.heapify(heap)

    merges = []
    next_id = 256
    target = vocab_size
    while next_id < target:
        # pop until a heap entry matches current stats (lazy invalidation)
        best = None
        while heap:
            negv, p = heapq.heappop(heap)
            if pair_stats.get(p, 0) == -negv and -negv > 0:
                best = p
                break
        if best is None:
            break
        a, b = best
        new_id = next_id
        next_id += 1
        merges.append((a, b))
        touched = set()
        for i in list(pair_where[best]):
            w = words[i]
            c = counts[i]
            # remove this word's current pair contributions
            for p in zip(w, w[1:]):
                pair_stats[p] -= c
                touched.add(p)
            # rebuild word with the merge applied
            neww = []
            j = 0
            L = len(w)
            while j < L:
                if j < L - 1 and w[j] == a and w[j + 1] == b:
                    neww.append(new_id)
                    j += 2
                else:
                    neww.append(w[j])
                    j += 1
            words[i] = neww
            # add back new pair contributions
            for p in zip(neww, neww[1:]):
                pair_stats[p] += c
                pair_where[p].add(i)
                touched.add(p)
        # best is fully consumed
        pair_stats.pop(best, None)
        pair_where.pop(best, None)
        touched.discard(best)
        for p in touched:
            v = pair_stats.get(p, 0)
            if v > 0:
                heapq.heappush(heap, (-v, p))
        if verbose and len(merges) % 200 == 0:
            print(f"  merges {len(merges)}  vocab {next_id}  "
                  f"last pair count {pair_stats.get(best, 0)}")

    return BPETokenizer(merges, pattern)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--vocab_size", type=int, default=1024)
    ap.add_argument("--out", default=_TOKENIZER_FILE)
    args = ap.parse_args()
    txt = open(args.data, encoding="utf-8").read()
    tok = train_bpe(txt, args.vocab_size)
    tok.save(args.out)
    # sanity: losslessness on a sample
    sample = txt[:200000]
    assert tok.decode(tok.encode(sample)) == sample, "round-trip failed!"
    n_bytes = len(txt.encode("utf-8"))
    n_tokens = len(tok.encode(txt))
    print(f"saved {args.out}  vocab={tok.vocab_size}  "
          f"bytes/token={n_bytes / n_tokens:.3f}  (corpus)")
