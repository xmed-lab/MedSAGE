#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch


def load(path: Path):
    return torch.load(path, map_location="cpu", weights_only=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoints", nargs="+", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    ckpts = [load(p) for p in args.checkpoints]
    keys = list(ckpts[0].get("policy", ckpts[0].get("agent")).keys())
    avg = {}
    for key in keys:
        vals = [c.get("policy", c.get("agent"))[key] for c in ckpts]
        if torch.is_floating_point(vals[0]):
            cur = torch.stack([v.float() for v in vals], dim=0).mean(dim=0)
            avg[key] = cur.to(dtype=vals[0].dtype)
        else:
            avg[key] = vals[0]
    out_ckpt = {"config": dict(ckpts[0].get("config", {}))}
    out_ckpt["policy"] = avg
    out_ckpt["agent"] = avg
    out_ckpt["averaged_from"] = [str(p) for p in args.checkpoints]
    out_ckpt.setdefault("config", {})["averaged_checkpoints"] = len(args.checkpoints)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out_ckpt, args.out)
    summary = {"out": str(args.out), "num_checkpoints": len(args.checkpoints), "checkpoints": [str(p) for p in args.checkpoints]}
    args.out.with_suffix(".summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
