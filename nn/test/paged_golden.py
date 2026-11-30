"""Writes `test/fixtures/paged_golden.json`: a seeded run of random operations on a paged KV pool (`src/paged.agc`),
kept by an independent model of its rules, and the state after each one, for `test/paged_test.agc` to replay and
compare. Standard library only. From `nn/`:

    python3 -I test/paged_golden.py > test/fixtures/paged_golden.json

The model also holds content: each grown position gets a token, written at its row of a store, and each copy is made
in the store first. A prompt reuses the named blocks its tokens start with, grows by the rest and names its full
blocks. After every step it checks that each table reads back the tokens of its sequence, that the ref count of a
block is how many live tables hold it, that no free or idle block is in a table, that only held or idle blocks have a
name, and that no table names block 0. At the end it checks that the run took every hard path at least once.
"""

import hashlib
import json
import random
import sys
from collections import OrderedDict

COUNT = 10
SIZE = 4
SEQUENCES = 4
STEPS = 300
SEED = 93
# Prompts start with one of these, so that they share blocks.
PREFIXES = [[1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 9, 9, 9, 9], [5, 5, 5, 5, 6, 6, 6, 6, 7, 7, 7]]


def chained(before, tokens):
    return hashlib.sha256((before + "|" + ",".join(str(t) for t in tokens)).encode()).hexdigest()


class Pool:
    def __init__(self, count, size):
        self.size = size
        self.refs = [0] * count
        self.free = list(range(count - 1, 0, -1))
        self.names = [""] * count
        self.named = {}
        self.idle = OrderedDict()
        self.evicted = 0
        self.revived = 0

    def available(self):
        return len(self.free) + len(self.idle)

    def take(self):
        if self.free:
            block = self.free.pop()
        else:
            block, _ = self.idle.popitem(last=False)
            del self.named[self.names[block]]
            self.names[block] = ""
            self.evicted += 1
        self.refs[block] = 1
        return block

    def hold(self, block):
        if self.refs[block] == 0:
            del self.idle[block]
            self.revived += 1
        self.refs[block] += 1

    def lose(self, block):
        self.refs[block] -= 1
        if self.refs[block] == 0:
            if self.names[block]:
                self.idle[block] = True
            else:
                self.free.append(block)

    def drop(self, blocks):
        for block in reversed(blocks):
            self.lose(block)

    def need(self, length):
        return -(-length // self.size)

    def grow(self, table, n):
        blocks, length = table
        new_length = length + n
        fresh = self.need(new_length) - len(blocks)
        shared = n > 0 and length % self.size != 0 and (self.refs[blocks[-1]] > 1 or self.names[blocks[-1]] != "")
        if fresh + shared > self.available():
            return None
        blocks = list(blocks)
        copies = []
        if shared:
            old = blocks[-1]
            new = self.take()
            blocks[-1] = new
            copies.append([old, new, length % self.size])
        for _ in range(fresh):
            blocks.append(self.take())
        if shared:
            self.lose(old)
        return (blocks, new_length), copies

    def publish(self, table, tokens):
        blocks, length = table
        name = ""
        for i in range(length // self.size):
            block = blocks[i]
            name = chained(name, tokens[i * self.size:(i + 1) * self.size])
            if self.names[block]:
                assert self.names[block] == name
                continue
            if name not in self.named:
                self.names[block] = name
                self.named[name] = block

    def reuse(self, tokens):
        room = (len(tokens) - 1) // self.size if tokens else 0
        found = []
        name = ""
        for i in range(room):
            name = chained(name, tokens[i * self.size:(i + 1) * self.size])
            if name not in self.named:
                break
            found.append(self.named[name])
        for block in found:
            self.hold(block)
        return (found, len(found) * self.size)

    def row(self, blocks, p):
        return blocks[p // self.size] * self.size + p % self.size

    def rows(self, table, reach):
        blocks, length = table
        return [self.row(blocks, p) for p in range(length)] + [0] * (reach - length)

    def idle_order(self):
        return list(self.idle.keys())


def check(pool, tables, held, store):
    count = [0] * len(pool.refs)
    for (blocks, length), tokens in zip(tables, held):
        assert len(blocks) == pool.need(length)
        assert 0 not in blocks
        assert [store.get(pool.row(blocks, p)) for p in range(length)] == tokens
        for block in blocks:
            count[block] += 1
    assert count == pool.refs
    assert len(set(pool.free)) == len(pool.free)
    assert not any(count[block] for block in pool.free)
    assert not any(count[block] for block in pool.idle)
    assert not set(pool.free) & set(pool.idle)
    for block, name in enumerate(pool.names):
        assert (name != "") == (block in pool.named.values())
        if name:
            assert pool.named[name] == block
            assert count[block] > 0 or block in pool.idle
    assert all(store.get(r, 0) == 0 for r in range(pool.size))


def write(pool, store, table, start, tokens, copies):
    for old, new, rows in copies:
        for r in range(rows):
            store[new * SIZE + r] = store[old * SIZE + r]
    for p, token in enumerate(tokens, start):
        store[pool.row(table[0], p)] = token


def main():
    rng = random.Random(SEED)
    pool = Pool(COUNT, SIZE)
    tables = [([], 0) for _ in range(SEQUENCES)]
    held = [[] for _ in range(SEQUENCES)]
    store = {}
    token = 1000
    depth = [0] * SEQUENCES
    cut = [False] * SEQUENCES
    seen = {
        "copy": 0,
        "cut then copy": 0,
        "fork chain": 0,
        "failed grow": 0,
        "shared full": 0,
        "named copy": 0,
        "reuse": 0,
        "revive": 0,
        "evict": 0,
    }
    steps = []
    for i in range(STEPS):
        seq = rng.randrange(SEQUENCES)
        other = rng.randrange(SEQUENCES)
        while other == seq:
            other = rng.randrange(SEQUENCES)
        kind = rng.choice(["grow", "grow", "grow", "fork", "release", "truncate", "prompt", "prompt", "publish"])
        blocks, length = tables[seq]
        arg = 0
        done = True
        copies = []
        tokens = []
        reused = 0
        if kind == "grow":
            arg = rng.choice([0, 1, 1, 1, 2, 3, 5, 9])
            if arg > 0 and length > 0 and length % SIZE == 0 and pool.refs[blocks[-1]] > 1:
                seen["shared full"] += 1
            named_copy = arg > 0 and length % SIZE != 0 and pool.refs[blocks[-1]] == 1 and pool.names[blocks[-1]] != ""
            grown = pool.grow(tables[seq], arg)
            if grown is None:
                done = False
                seen["failed grow"] += 1
            else:
                tables[seq], copies = grown
                fresh = list(range(token + 1, token + 1 + arg))
                token += arg
                write(pool, store, tables[seq], length, fresh, copies)
                held[seq] = held[seq] + fresh
                if copies:
                    seen["copy"] += 1
                    seen["named copy"] += named_copy
                    seen["cut then copy"] += cut[seq]
                if arg > 0:
                    cut[seq] = False
        elif kind == "fork":
            pool.drop(tables[other][0])
            for block in blocks:
                pool.hold(block)
            tables[other] = (list(blocks), length)
            held[other] = list(held[seq])
            depth[other] = depth[seq] + 1
            cut[other] = False
            if depth[other] >= 2:
                seen["fork chain"] += 1
        elif kind == "release":
            pool.drop(blocks)
            tables[seq] = ([], 0)
            held[seq] = []
            depth[seq] = 0
            cut[seq] = False
        elif kind == "truncate":
            arg = rng.randrange(length + 1)
            keep = pool.need(arg)
            pool.drop(blocks[keep:])
            tables[seq] = (blocks[:keep], arg)
            held[seq] = held[seq][:arg]
            last = blocks[keep - 1] if keep else 0
            cut[seq] = arg % SIZE != 0 and (pool.refs[last] > 1 or pool.names[last] != "")
        elif kind == "prompt":
            tokens = rng.choice(PREFIXES) + [rng.randrange(10) for _ in range(rng.randrange(5))]
            pool.drop(blocks)
            held[seq] = []
            depth[seq] = 0
            cut[seq] = False
            revived = pool.revived
            table = pool.reuse(tokens)
            reused = table[1]
            assert [store.get(pool.row(table[0], p)) for p in range(reused)] == tokens[:reused]
            if reused:
                seen["reuse"] += 1
                seen["revive"] += pool.revived > revived
            grown = pool.grow(table, len(tokens) - reused)
            if grown is None:
                done = False
                pool.drop(table[0])
                tables[seq] = ([], 0)
            else:
                tables[seq], copies = grown
                write(pool, store, tables[seq], reused, tokens[reused:], copies)
                held[seq] = list(tokens)
                pool.publish(tables[seq], tokens)
        else:
            pool.publish(tables[seq], held[seq])
        seen["evict"] = pool.evicted
        check(pool, tables, held, store)
        reaches = [t[1] + (i + k) % 3 for k, t in enumerate(tables)]
        steps.append(
            {
                "op": kind,
                "seq": seq,
                "other": other,
                "arg": arg,
                "tokens": tokens,
                "reused": reused,
                "ok": done,
                "copies": copies,
                "refs": list(pool.refs),
                "free": list(pool.free),
                "named": [name != "" for name in pool.names],
                "idle": pool.idle_order(),
                "blocks": [list(t[0]) for t in tables],
                "lengths": [t[1] for t in tables],
                "held": [list(h) for h in held],
                "reaches": reaches,
                "rows": [pool.rows(t, r) for t, r in zip(tables, reaches)],
            }
        )
    missing = [name for name, n in seen.items() if n == 0]
    assert not missing, f"the run never took {missing}: change SEED"
    golden = {"count": COUNT, "size": SIZE, "sequences": SEQUENCES, "seen": seen, "steps": steps}
    json.dump(golden, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


main()
