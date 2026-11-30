"""Writes `test/fixtures/ngram_golden.json`: the hashed n-gram ids of Qwen4-Exp (Qwen3.8-Flash-Next, ml#436) and the
embedding rows they pick, for `test/ngram_test.agc` to compare with `nn/ngram.agc`. An independent model in plain
Python: a line-for-line copy of `_splitmix64`, `_build_layer_multipliers`, `_is_prime`, `_find_nth_prime_after` and
`Qwen4ExpTextNGramEmbedding` (its `__init__`, `_shift_right_ignore_eos` and `forward`, one row and no batch) of
Hugging Face's `models/qwen4_exp/modular_qwen4_exp.py` (transformers `main`, May 2026), with Python integers in place
of `torch.long` (no product reaches 2^63: a multiplier is below `(2^63 - 1) // vocab_size`). Standard library only.
From `nn/`:

    python3 -I test/ngram_golden.py > test/fixtures/ngram_golden.json
"""

import json
import math
import random

_MASK64 = (1 << 64) - 1
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_PRIME_1 = 10007


def _splitmix64(value):
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(unigram_vocab_size, ngram_size, ple_layer_index, seed):
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return multipliers


def _is_prime(value):
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    for divisor in range(3, math.isqrt(value) + 1, 2):
        if value % divisor == 0:
            return False
    return True


def _find_nth_prime_after(start, count):
    prime = start
    for _ in range(count):
        prime += 1
        while not _is_prime(prime):
            prime += 1
    return prime


class NGram:
    """`Qwen4ExpTextNGramEmbedding` without the table: the sizes, the offsets, the multipliers and the ids."""

    def __init__(self, cfg):
        self.ngram_size = cfg["ngram_size"]
        self.context_len = self.ngram_size - 1
        self.heads_per_ngram = cfg["heads_per_ngram"]
        self.ngram_heads = (self.ngram_size - 1) * self.heads_per_ngram
        self.ple_layer_index = cfg["layer"]
        self.eos_token_id = cfg["eos"]
        self.head_vocab_sizes = []
        self.head_offsets = []
        self.total_vocab_size = 0
        for head_idx in range(self.ngram_heads):
            global_head_idx = self.ple_layer_index * self.ngram_heads + head_idx
            size = _find_nth_prime_after(cfg["vocab_base"] - 1, global_head_idx + 1)
            self.head_vocab_sizes.append(size)
            self.head_offsets.append(self.total_vocab_size)
            self.total_vocab_size += size
        self.layer_multipliers = _build_layer_multipliers(
            cfg["vocab_size"], self.ngram_size, self.ple_layer_index, cfg["seed"]
        )
        divisor = cfg["divisor"]
        self.padded_vocab_size = math.ceil(self.total_vocab_size / divisor) * divisor

    def shift_right_ignore_eos(self, token_ids, shift):
        if shift == 0:
            return list(token_ids)
        out = []
        previous_eos = -1
        for position, token in enumerate(token_ids):
            segment_start = previous_eos + 1
            source = position - shift
            if position - segment_start >= shift and source >= 0:
                out.append(token_ids[source])
            else:
                out.append(self.eos_token_id)
            if token == self.eos_token_id:
                previous_eos = position
        return out

    def ids(self, context, input_ids):
        token_history = list(context) + list(input_ids)
        shifted = [self.shift_right_ignore_eos(token_history, shift) for shift in range(self.ngram_size)]
        rows = [[] for _ in token_history]
        for ngram in range(2, self.ngram_size + 1):
            start = (ngram - 2) * self.heads_per_ngram
            sizes = self.head_vocab_sizes[start : start + self.heads_per_ngram]
            offsets = self.head_offsets[start : start + self.heads_per_ngram]
            for p in range(len(token_history)):
                mixed = shifted[0][p] * self.layer_multipliers[0]
                for position in range(1, ngram):
                    mixed ^= shifted[position][p] * self.layer_multipliers[position]
                rows[p].extend(mixed % size + offset for size, offset in zip(sizes, offsets))
        return rows[-len(input_ids) :]


def case(cfg, rng, sequences, embed_dim=None):
    model = NGram(cfg)
    out = dict(
        config=cfg,
        multipliers=model.layer_multipliers,
        sizes=model.head_vocab_sizes,
        offsets=model.head_offsets,
        rows=model.padded_vocab_size,
        runs=[],
    )
    for ids in sequences:
        # The whole sequence after an empty cache (the context is all EOS), then the same sequence in two chunks: the
        # second chunk's context is the last `ngram_size - 1` tokens before it, as the cache keeps them.
        eos_context = [cfg["eos"]] * model.context_len
        whole = model.ids(eos_context, ids)
        cut = len(ids) // 2
        history = eos_context + ids[:cut]
        tail = model.ids(history[-model.context_len :], ids[cut:])
        assert tail == whole[cut:], "a chunk after its context must give the ids of the whole run"
        out["runs"].append(dict(ids=ids, ids_of=whole, cut=cut))
    if embed_dim is not None:
        table = [[round(rng.uniform(-1, 1), 4) for _ in range(embed_dim)] for _ in range(model.padded_vocab_size)]
        out["table"] = table
        out["embedded"] = [[x for row_id in row for x in table[row_id]] for row in out["runs"][0]["ids_of"]]
    return out


def main():
    rng = random.Random(436)
    small = dict(vocab_size=16, ngram_size=3, heads_per_ngram=2, vocab_base=40, divisor=8, seed=1234, eos=15, layer=0)
    wide = dict(vocab_size=300, ngram_size=4, heads_per_ngram=3, vocab_base=1000, divisor=128, seed=7, eos=299,
                layer=1)
    flash = dict(vocab_size=248320, ngram_size=3, heads_per_ngram=8, vocab_base=20_000_000, divisor=128, seed=1234,
                 eos=248044, layer=0)
    cases = [
        case(small, rng, [[3, 1, 4, 1, 5, 9, 2, 6], [15, 2, 7, 15, 15, 3, 8, 2, 15, 4]], embed_dim=3),
        case(wide, rng, [[rng.randrange(300) for _ in range(12)], [5, 299, 6, 7, 8, 299, 9, 10, 11]]),
        case(flash, rng, [[248044, 9707, 11, 1879, 248044, 3555, 89, 12]]),
    ]
    print(json.dumps(dict(cases=cases)))


if __name__ == "__main__":
    main()
