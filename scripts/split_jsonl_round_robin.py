#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out_dir", required=True, type=Path)
    parser.add_argument("--num_shards", type=int, default=8)
    parser.add_argument("--prefix", default="shard")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    handles = []
    counts = [0 for _ in range(args.num_shards)]
    try:
        for i in range(args.num_shards):
            handles.append((args.out_dir / f"{args.prefix}_{i}.jsonl").open("w", encoding="utf-8"))
        with args.input.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                shard = idx % args.num_shards
                handles[shard].write(line)
                counts[shard] += 1
    finally:
        for h in handles:
            h.close()

    for i, n in enumerate(counts):
        print(f"{args.out_dir / f'{args.prefix}_{i}.jsonl'}\t{n}")


if __name__ == "__main__":
    main()
