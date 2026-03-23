"""
Reshard existing bc_cache shards into smaller ones without reprocessing raw data.

Usage:
    python autoresearch/reshard.py [--shard-size 5000]
"""

import json
import shutil
import argparse
from pathlib import Path

import torch

CACHE_DIR = Path(__file__).resolve().parent.parent / "data" / "bc_cache"


def main(new_shard_size: int):
    meta_path = CACHE_DIR / "meta.json"
    meta = json.loads(meta_path.read_text())
    old_num_shards = meta["num_shards"]
    old_paths = [CACHE_DIR / f"shard_{i:04d}.pt" for i in range(old_num_shards)]

    tmp_dir = CACHE_DIR / "_reshard_tmp"
    tmp_dir.mkdir(exist_ok=True)
    print(f"Resharding {old_num_shards} shards → target shard size {new_shard_size:,}")
    print(f"Writing to temp dir: {tmp_dir}")

    buf_states, buf_slots, buf_gimmicks = [], [], []
    new_idx = 0

    def flush(buf_s, buf_sl, buf_g, force=False):
        nonlocal new_idx
        states   = torch.cat(buf_s)
        slots    = torch.cat(buf_sl)
        gimmicks = torch.cat(buf_g)
        while len(slots) >= new_shard_size or (force and len(slots) > 0):
            end = min(new_shard_size, len(slots))
            torch.save(
                {"states": states[:end], "slots": slots[:end], "gimmicks": gimmicks[:end]},
                tmp_dir / f"shard_{new_idx:04d}.pt",
            )
            print(f"  wrote shard_{new_idx:04d}.pt ({end:,} samples)")
            new_idx += 1
            states, slots, gimmicks = states[end:], slots[end:], gimmicks[end:]
        return [states], [slots], [gimmicks]

    for i, path in enumerate(old_paths):
        print(f"loading old shard {i+1}/{old_num_shards} ...", end="\r")
        shard = torch.load(path, weights_only=True)
        buf_states.append(shard["states"])
        buf_slots.append(shard["slots"])
        buf_gimmicks.append(shard["gimmicks"])
        del shard
        buf_states, buf_slots, buf_gimmicks = flush(buf_states, buf_slots, buf_gimmicks)

    buf_states, buf_slots, buf_gimmicks = flush(buf_states, buf_slots, buf_gimmicks, force=True)

    # All new shards written safely — now swap them in
    print(f"\nSwapping {new_idx} new shards into place...")
    for i in range(old_num_shards):
        (CACHE_DIR / f"shard_{i:04d}.pt").unlink(missing_ok=True)
    for i in range(new_idx):
        shutil.move(str(tmp_dir / f"shard_{i:04d}.pt"), CACHE_DIR / f"shard_{i:04d}.pt")
    tmp_dir.rmdir()

    meta["num_shards"] = new_idx
    meta_path.write_text(json.dumps(meta))
    print(f"Done: {old_num_shards} shards → {new_idx} shards of ~{new_shard_size:,} samples each")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--shard-size", type=int, default=5_000)
    args = parser.parse_args()
    main(args.shard_size)
