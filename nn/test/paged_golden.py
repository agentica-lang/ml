"""Writes `test/fixtures/paged_golden.json`: a seeded run of random operations on a paged KV pool (`src/paged.agc`),
kept by an independent model of its rules, and the state after each one, for `test/paged_test.agc` to replay and
compare. Standard library only. From `nn/`:

    python3 -I test/paged_golden.py > test/fixtures/paged_golden.json

The model also holds content: each grown position gets a new token, written at its row of a store, and each copy is
made in the store first. After every step it checks that each table reads back the tokens of its sequence, that the
ref count of a block is how many live tables hold it, that no free block is in a table and that no table names block
0. At the end it checks that the run took every hard path at least once.
"""

import json
import random
import sys

COUNT = 12
SIZE = 4
SEQUENCES = 4
STEPS = 240
SEED = 92


class Pool:
    def __init__(self, count, size):
        self.size = size
        self.refs = [0] * count
        self.free = list(range(count - 1, 0, -1))

    def take(self):
        block = self.free.pop()
        self.refs[block] = 1
        return block

    def drop(self, blocks):
        for block in blocks:
            self.refs[block] -= 1
            if self.refs[block] == 0:
                self.free.append(block)

    def need(self, length):
        return -(-length // self.size)

    def grow(self, table, n):
        blocks, length = table
        new_length = length + n
        fresh = self.need(new_length) - len(blocks)
        shared = n > 0 and length % self.size != 0 and self.refs[blocks[-1]] > 1
        if fresh + shared > len(self.free):
            return None
        blocks = list(blocks)
        copies = []
        if shared:
            old = blocks[-1]
            new = self.take()
            self.refs[old] -= 1
            blocks[-1] = new
            copies.append([old, new, length % self.size])
        for _ in range(fresh):
            blocks.append(self.take())
        return (blocks, new_length), copies

    def row(self, blocks, p):
        return blocks[p // self.size] * self.size + p % self.size

    def rows(self, table, reach):
        blocks, length = table
        return [self.row(blocks, p) for p in range(length)] + [0] * (reach - length)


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
    assert all(store.get(r, 0) == 0 for r in range(pool.size))


def main():
    rng = random.Random(SEED)
    pool = Pool(COUNT, SIZE)
    tables = [([], 0) for _ in range(SEQUENCES)]
    held = [[] for _ in range(SEQUENCES)]
    store = {}
    token = 0
    depth = [0] * SEQUENCES
    cut_shared = [False] * SEQUENCES
    seen = {"copy": 0, "cut then copy": 0, "fork chain": 0, "failed grow": 0, "shared full": 0}
    steps = []
    for i in range(STEPS):
        seq = rng.randrange(SEQUENCES)
        other = rng.randrange(SEQUENCES)
        while other == seq:
            other = rng.randrange(SEQUENCES)
        kind = rng.choice(["grow", "grow", "grow", "grow", "fork", "release", "truncate"])
        blocks, length = tables[seq]
        arg = 0
        done = True
        copies = []
        if kind == "grow":
            arg = rng.choice([0, 1, 1, 1, 2, 3, 5, 9, 13])
            if arg > 0 and length > 0 and length % SIZE == 0 and pool.refs[blocks[-1]] > 1:
                seen["shared full"] += 1
            grown = pool.grow(tables[seq], arg)
            if grown is None:
                done = False
                seen["failed grow"] += 1
            else:
                tables[seq], copies = grown
                for old, new, rows in copies:
                    for r in range(rows):
                        store[new * SIZE + r] = store[old * SIZE + r]
                    seen["copy"] += 1
                    if cut_shared[seq]:
                        seen["cut then copy"] += 1
                new_blocks = tables[seq][0]
                for p in range(length, length + arg):
                    token += 1
                    store[pool.row(new_blocks, p)] = token
                    held[seq] = held[seq] + [token]
                if arg > 0:
                    cut_shared[seq] = False
        elif kind == "fork":
            pool.drop(tables[other][0])
            for block in blocks:
                pool.refs[block] += 1
            tables[other] = (list(blocks), length)
            held[other] = list(held[seq])
            depth[other] = depth[seq] + 1
            cut_shared[other] = False
            if depth[other] >= 2:
                seen["fork chain"] += 1
        elif kind == "release":
            pool.drop(blocks)
            tables[seq] = ([], 0)
            held[seq] = []
            depth[seq] = 0
            cut_shared[seq] = False
        else:
            arg = rng.randrange(length + 1)
            keep = pool.need(arg)
            pool.drop(blocks[keep:])
            tables[seq] = (blocks[:keep], arg)
            held[seq] = held[seq][:arg]
            cut_shared[seq] = arg % SIZE != 0 and pool.refs[blocks[keep - 1]] > 1
        check(pool, tables, held, store)
        reaches = [t[1] + (i + k) % 3 for k, t in enumerate(tables)]
        steps.append(
            {
                "op": kind,
                "seq": seq,
                "other": other,
                "arg": arg,
                "ok": done,
                "copies": copies,
                "refs": list(pool.refs),
                "free": list(pool.free),
                "blocks": [list(t[0]) for t in tables],
                "lengths": [t[1] for t in tables],
                "reaches": reaches,
                "rows": [pool.rows(t, r) for t, r in zip(tables, reaches)],
            }
        )
    missing = [name for name, n in seen.items() if n == 0]
    assert not missing, f"the run never took {missing}: change SEED"
    json.dump({"count": COUNT, "size": SIZE, "sequences": SEQUENCES, "seen": seen, "steps": steps}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


main()
