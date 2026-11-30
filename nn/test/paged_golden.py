"""Writes `test/fixtures/paged_golden.json`: a seeded run of random operations on a paged KV pool (`src/paged.agc`),
kept by an independent model of its rules, and the state after each one, for `test/paged_test.agc` to replay and
compare. Standard library only. From `nn/`:

    python3 -I test/paged_golden.py > test/fixtures/paged_golden.json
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
            copies.append([old, new])
        for _ in range(fresh):
            blocks.append(self.take())
        return (blocks, new_length), copies

    def rows(self, table):
        blocks, length = table
        return [blocks[p // self.size] * self.size + p % self.size for p in range(length)]


def main():
    rng = random.Random(SEED)
    pool = Pool(COUNT, SIZE)
    tables = [([], 0) for _ in range(SEQUENCES)]
    steps = []
    for _ in range(STEPS):
        seq = rng.randrange(SEQUENCES)
        other = rng.randrange(SEQUENCES)
        kind = rng.choice(["grow", "grow", "grow", "grow", "fork", "release", "truncate"])
        blocks, length = tables[seq]
        arg = 0
        done = True
        copies = []
        if kind == "grow":
            arg = rng.choice([0, 1, 1, 1, 2, 3, 5, 9, 13])
            grown = pool.grow(tables[seq], arg)
            if grown is None:
                done = False
            else:
                tables[seq], copies = grown
        elif kind == "fork":
            if other == seq:
                kind = "grow"
            else:
                pool.drop(tables[other][0])
                for block in blocks:
                    pool.refs[block] += 1
                tables[other] = (list(blocks), length)
        elif kind == "release":
            pool.drop(blocks)
            tables[seq] = ([], 0)
        else:
            arg = rng.randrange(length + 1)
            keep = pool.need(arg)
            pool.drop(blocks[keep:])
            tables[seq] = (blocks[:keep], arg)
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
                "rows": [pool.rows(t) for t in tables],
            }
        )
    json.dump({"count": COUNT, "size": SIZE, "sequences": SEQUENCES, "steps": steps}, sys.stdout, separators=(",", ":"))
    sys.stdout.write("\n")


main()
