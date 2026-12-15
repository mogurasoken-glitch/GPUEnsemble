#!/usr/bin/env python3
"""How uneven the use of the experts is, from files GPUE_EXPERT_STATS wrote.

usage: expert_stats.py STATS [--train EARLIER_STATS] [--n 32,64,96,128,144]

Prints, for each N, the share of the picks that the N most picked experts of a layer take (the smallest
and the mean over the layers). With --train (an earlier copy of the same growing file) the N experts are
chosen from the earlier counts and measured on the picks made after it: what a table chosen from other
text would catch.
"""
import argparse


def read(path):
    layers = {}
    with open(path) as f:
        for line in f:
            name, _, counts = line.partition(":")
            if name.startswith("blk.") and counts.strip():
                layers[int(name.split(".")[1])] = [int(c) for c in counts.split()]
    return layers


def main():
    p = argparse.ArgumentParser()
    p.add_argument("stats")
    p.add_argument("--train")
    p.add_argument("--n", default="32,64,96,128,144")
    a = p.parse_args()
    total = read(a.stats)
    train = read(a.train) if a.train else total
    test = {il: [c - (train[il][e] if a.train else 0) for e, c in enumerate(counts)] for il, counts in total.items()
            if il in train}
    picks = sum(sum(c) for c in test.values())
    print(f"{len(test)} layers, {len(next(iter(test.values())))} experts, {picks} picks measured"
          + (f" (experts chosen from {sum(sum(c) for c in train.values())} earlier picks)" if a.train else ""))
    for n in [int(x) for x in a.n.split(",")]:
        shares = []
        for il, counts in sorted(test.items()):
            order = sorted(range(len(counts)), key=lambda e: -train[il][e])[:n]
            if sum(counts) > 0:
                shares.append(sum(counts[e] for e in order) / sum(counts))
        print(f"N {n:4d}: smallest {min(shares):.3f}, mean {sum(shares) / len(shares):.3f}")
    never = [sum(1 for c in counts if c == 0) for counts in total.values()]
    print(f"experts never picked: {min(never)} to {max(never)} a layer")


if __name__ == "__main__":
    main()
