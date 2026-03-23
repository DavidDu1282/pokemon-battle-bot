"""
Pokemon behavioral cloning data preparation.
Reads from MongoDB, parses replays, caches pre-computed state tensors.

Run this ONCE in the main project venv (needs poke-env + pokemon_ai):
    python autoresearch/pokemon_prepare.py

pokemon_train.py (autoresearch venv, torch-only) loads the cache at training time.
"""

import io
import json
import os
import sys
import time
import threading
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn.functional as F
import random
from torch.utils.data import Dataset, DataLoader, IterableDataset

# Make pokemon_ai importable — lazy, only triggered when build_cache() runs
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Public constants (imported by pokemon_train.py)
# ---------------------------------------------------------------------------

TIME_BUDGET = 1500           # 25 minutes
NUM_SLOTS = 9                # 4 moves + 5 switches; fixed forever
GIMMICK_ACTIONS = ["none"]   # Extend here: append "tera", "dynamax", "zmove", etc.
                              # Then update _action_to_gimmick(), rebuild cache, fine-tune.
NUM_GIMMICKS = len(GIMMICK_ACTIONS)
D_MODEL = 256
SEQ_LEN = 64

CACHE_DIR = Path(
    os.environ.get(
        "POKEMON_CACHE_DIR",
        str(Path(__file__).resolve().parent.parent / "data" / "bc_cache"),
    )
)
SHARD_SIZE = 5_000

# ---------------------------------------------------------------------------
# Action encoding
# ---------------------------------------------------------------------------

def _normalize(s: str) -> str:
    return s.lower().replace("-", "").replace(" ", "")


def _get_action_options(state_dict: dict, perspective: str) -> tuple[list, list]:
    """
    Derives available moves and bench species from the 'team' dict in the current
    parser format. ParsedBattleState.to_dict() has no separate 'active_pokemon' or
    'bench' keys — active/bench status is encoded per-pokemon via poke['active'].
    """
    player_state = state_dict.get(f"{perspective}_state") or {}
    team = player_state.get("team") or {}
    moves = []
    bench_species = []
    for species, poke in team.items():
        if poke.get("active", False):
            moves = poke.get("moves", [])
        else:
            bench_species.append(species)
    return moves, bench_species


def _action_to_slot(action: dict, state_dict: dict, perspective: str) -> int:
    """Returns slot index 0-8, or -1 on failure (sample will be skipped)."""
    moves, bench_species = _get_action_options(state_dict, perspective)
    action_type = action.get("type", "")
    try:
        if action_type == "move":
            target = _normalize(action.get("move", ""))
            return [_normalize(m) for m in moves].index(target)
        elif action_type in ("switch", "tera"):
            target = _normalize(action.get("species", ""))
            return [_normalize(s) for s in bench_species].index(target) + 4
    except (ValueError, IndexError):
        pass
    return -1


def _action_to_gimmick(action: dict) -> int:
    """Returns gimmick index into GIMMICK_ACTIONS. Phase 1: always 0 ('none')."""
    # Future: gimmick = action.get("gimmick"); return GIMMICK_ACTIONS.index(gimmick)
    return 0


# ---------------------------------------------------------------------------
# Worker import — lives in pokemon_worker.py (torch-free) to avoid Windows
# DLL access violations when many subprocesses load torch concurrently.
# ---------------------------------------------------------------------------

from autoresearch.pokemon_worker import parse_doc_batch as _parse_doc_batch


# ---------------------------------------------------------------------------
# Cache build (runs in main project venv only)
# ---------------------------------------------------------------------------

def build_cache(force: bool = False, limit: int = 0) -> None:
    """
    Convert all MongoDB replays to pre-computed bfloat16 state tensors.
    Writes sharded .pt files to CACHE_DIR.

    Must be run in the main project venv (poke-env required).
    Supports resume: re-run after an interrupted run to continue from the last shard.
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "meta.json"
    progress_path = CACHE_DIR / "progress.json"

    # if not force and meta_path.exists():
    #     print(f"Cache already exists at {CACHE_DIR}. Pass --force to rebuild.")
    #     return

    # Resume detection: find existing shards and completed batch indices
    existing_shards = sorted(CACHE_DIR.glob("shard_*.pt"))
    completed_batch_indices: set[int] = set()

    if existing_shards and not force:
        shard_idx = len(existing_shards)
        total_written = shard_idx * SHARD_SIZE  # approximate; used for logging only
        if progress_path.exists():
            prog = json.loads(progress_path.read_text())
            completed_batch_indices = set(prog.get("completed_batches", []))
        print(f"Resuming: found {shard_idx} existing shards (~{total_written} samples), "
              f"{len(completed_batch_indices)} completed batches.")
    else:
        if force:
            for s in existing_shards:
                s.unlink()
            if progress_path.exists():
                progress_path.unlink()
        shard_idx = 0
        total_written = 0

    from data_processing.replay_downloader.utils import get_mongo_collection
    from pokemon_ai.processors.input_processor import GameStateInputProcessor

    collection = get_mongo_collection()
    if collection is None:
        raise ConnectionError("Failed to connect to MongoDB.")

    docs = list(collection.find({"log": {"$exists": True, "$ne": None}, "rating": {"$gte": 1500}}))
    print(f"Found {len(docs)} replay documents in MongoDB.")
    if limit > 0:
        docs = docs[:limit]
        print(f"Limiting to {limit} replays (--limit).")

    # Workers do pure-Python parsing only (no torch), so we can use all cores safely.
    # Inference runs on GPU with process_batch (batch-64): GPU wins over CPU here.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = GameStateInputProcessor(d_model=D_MODEL, max_seq_len=SEQ_LEN).to(device)
    processor.train(False)

    n_workers = os.cpu_count() or 4
    batch_size = 100
    batches = [
        [doc["log"] for doc in docs[i:i + batch_size]]
        for i in range(0, len(docs), batch_size)
    ]
    remaining_batches = [(i, b) for i, b in enumerate(batches) if i not in completed_batch_indices]
    n_skipped_batches = len(batches) - len(remaining_batches)
    print(f"Parsing {len(remaining_batches)}/{len(batches)} batches "
          f"({n_skipped_batches} already completed) across {n_workers} workers "
          f"(inference on {device} in main process)...")

    INFER_BATCH = 64  # state dicts to process in one processor.process_batch() call

    buf_states, buf_slots, buf_gimmicks = [], [], []
    skip_totals = {"parse_error": 0, "to_dict_error": 0, "slot_not_found": 0, "processor_error": 0}
    skip_examples = {}
    replays_done = n_skipped_batches * batch_size
    t0 = time.time()

    # Accumulation buffer for batched inference
    infer_states, infer_slots, infer_gimmicks = [], [], []

    first_sample_logged = [False]

    def _flush_infer_buf():
        """Run process_batch on the accumulated state dicts, then drain into buf_*."""
        if not infer_states:
            return
        try:
            with torch.inference_mode():
                batch_tensors, valid_indices, extract_err = processor.process_batch(infer_states, device=device)
            n_failed = len(infer_states) - len(valid_indices)
            if n_failed > 0:
                skip_totals["processor_error"] += n_failed
                if extract_err and "processor_error" not in skip_examples:
                    skip_examples["processor_error"] = f"[extract] {extract_err}"
                    print(f"  [PROC ERROR sample] {extract_err}", flush=True)
            for out_idx, src_idx in enumerate(valid_indices):
                buf_states.append(batch_tensors[out_idx].bfloat16().cpu())
                buf_slots.append(infer_slots[src_idx])
                buf_gimmicks.append(infer_gimmicks[src_idx])
                if not first_sample_logged[0]:
                    state = infer_states[src_idx]
                    slot = infer_slots[src_idx]
                    active_moves = []
                    for poke in (state.get("p1_state") or {}).get("team", {}).values():
                        if poke.get("active"):
                            active_moves = poke.get("moves", [])
                            break
                    print(f"  [SAMPLE] slot={slot} active_moves={active_moves} tensor_shape={tuple(batch_tensors[out_idx].shape)}")
                    first_sample_logged[0] = True
                if len(buf_states) >= SHARD_SIZE:
                    _flush_shard()
        except Exception as e:
            skip_totals["processor_error"] += len(infer_states)
            import traceback
            tb = traceback.format_exc()
            if "processor_error" not in skip_examples:
                skip_examples["processor_error"] = f"{type(e).__name__}: {e}\n{tb[-400:]}"
            # Always print the first batch-level failure immediately so we don't have to wait
            print(f"  [ERROR] process_batch failed: {type(e).__name__}: {e}\n{tb[-400:]}", flush=True)
        finally:
            infer_states.clear()
            infer_slots.clear()
            infer_gimmicks.clear()

    def _flush_shard():
        nonlocal shard_idx, total_written
        if not buf_states:
            return
        shard_path = CACHE_DIR / f"shard_{shard_idx:04d}.pt"
        torch.save({
            "states":   torch.stack(buf_states),
            "slots":    torch.tensor(buf_slots,    dtype=torch.long),
            "gimmicks": torch.tensor(buf_gimmicks, dtype=torch.long),
        }, shard_path)
        total_written += len(buf_states)
        print(f"  Shard {shard_idx}: {len(buf_states)} samples -> {shard_path}")
        shard_idx += 1
        buf_states.clear(); buf_slots.clear(); buf_gimmicks.clear()

    with ProcessPoolExecutor(max_workers=n_workers) as executor:
        futures = {
            executor.submit(_parse_doc_batch, batch): (batch_i, len(batch))
            for batch_i, batch in remaining_batches
        }

        for future in as_completed(futures):
            batch_i, n_docs = futures[future]
            replays_done += n_docs
            try:
                pairs, skips, examples = future.result()
            except Exception as exc:
                print(f"  Batch error: {exc}")
                skip_totals["parse_error"] += n_docs
            else:
                for k in skip_totals:
                    skip_totals[k] += skips.get(k, 0)
                for k, v in examples.items():
                    if k not in skip_examples:
                        skip_examples[k] = v

                for state_dict, slot, gimmick in pairs:
                    infer_states.append(state_dict)
                    infer_slots.append(slot)
                    infer_gimmicks.append(gimmick)
                    if len(infer_states) >= INFER_BATCH:
                        _flush_infer_buf()

            completed_batch_indices.add(batch_i)
            progress_path.write_text(json.dumps({"completed_batches": sorted(completed_batch_indices)}))

            total_skipped = sum(skip_totals.values())
            elapsed = time.time() - t0
            print(f"  Replays: {replays_done}/{len(docs)} | "
                  f"Cached: {total_written + len(buf_states)} | "
                  f"Skipped: {total_skipped} "
                  f"(parse={skip_totals['parse_error']} to_dict={skip_totals['to_dict_error']} "
                  f"slot={skip_totals['slot_not_found']} proc={skip_totals['processor_error']}) | "
                  f"{elapsed:.0f}s")

    _flush_infer_buf()  # drain any remaining state dicts
    _flush_shard()      # final partial shard

    meta = {
        "num_shards": shard_idx,
        "total_samples": total_written,
        "d_model": D_MODEL,
        "seq_len": SEQ_LEN,
        "num_slots": NUM_SLOTS,
        "num_gimmicks": NUM_GIMMICKS,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
    if progress_path.exists():
        progress_path.unlink()
    total_skipped = sum(skip_totals.values())
    print(f"\nDone. {total_written} samples in {shard_idx} shards. {total_skipped} total skipped.")
    print(f"  Skip breakdown: {skip_totals}")
    if skip_examples:
        print("  Skip examples (one per category):")
        for k, v in skip_examples.items():
            print(f"    [{k}] {v}")


# ---------------------------------------------------------------------------
# Dataset & DataLoaders (used by pokemon_train.py — no poke-env needed)
# ---------------------------------------------------------------------------

class _PokemonDataset(Dataset):
    """Single shard loaded into RAM."""

    def __init__(self, states: torch.Tensor, slots: torch.Tensor, gimmicks: torch.Tensor):
        self.states = states
        self.slots = slots
        self.gimmicks = gimmicks

    def __len__(self):
        return len(self.slots)

    def __getitem__(self, idx):
        return self.states[idx].float(), self.slots[idx], self.gimmicks[idx]


class _ShardedIterableDataset(IterableDataset):
    """Streams shards one at a time, shuffling shard order and within each shard.

    Keeps only one shard in RAM at a time, so memory usage is ~shard_size not total.
    """

    def __init__(self, shard_paths: list):
        self.shard_paths = shard_paths

    def __iter__(self):
        paths = list(self.shard_paths)
        random.shuffle(paths)
        if not paths:
            return

        # Prefetch: load next shard in a background thread while yielding current,
        # so SSD IO overlaps with GPU compute instead of stalling after each shard.
        next_shard = [None]
        load_err   = [None]

        def _load(path):
            try:
                next_shard[0] = torch.load(path, weights_only=True)
            except Exception as e:
                load_err[0] = e

        t = threading.Thread(target=_load, args=(paths[0],), daemon=True)
        t.start()

        for i, path in enumerate(paths):
            t.join()
            if load_err[0]:
                raise load_err[0]
            shard = next_shard[0]
            next_shard[0] = None

            # Kick off the next shard load immediately while we yield current
            if i + 1 < len(paths):
                load_err[0] = None
                t = threading.Thread(target=_load, args=(paths[i + 1],), daemon=True)
                t.start()

            states   = shard["states"]
            slots    = shard["slots"]
            gimmicks = shard["gimmicks"]
            perm = torch.randperm(len(slots))
            for j in perm:
                yield states[j].float(), slots[j], gimmicks[j]


def get_loaders(batch_size: int = 256, val_frac: float = 0.1):
    """Returns (train_loader, val_loader).

    Train: streams shards one at a time — O(shard) RAM, not O(total).
    Val:   loads the last ceil(val_frac * num_shards) shards into RAM for stable eval.
    """
    meta_path = CACHE_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Cache not found at {CACHE_DIR}. Run: python autoresearch/pokemon_prepare.py"
        )
    meta = json.loads(meta_path.read_text())

    all_paths = [CACHE_DIR / f"shard_{i:04d}.pt" for i in range(meta["num_shards"])]
    n_val_shards = max(1, round(len(all_paths) * val_frac))
    train_paths = all_paths[:-n_val_shards]
    val_paths   = all_paths[-n_val_shards:]

    # Val: load into RAM (only a few shards)
    val_states, val_slots, val_gimmicks = [], [], []
    for path in val_paths:
        shard = torch.load(path, weights_only=True)
        val_states.append(shard["states"])
        val_slots.append(shard["slots"])
        val_gimmicks.append(shard["gimmicks"])
    val_ds = _PokemonDataset(
        torch.cat(val_states), torch.cat(val_slots), torch.cat(val_gimmicks)
    )

    train_ds = _ShardedIterableDataset(train_paths)

    # num_workers=0: single process, so only one shard ever loads at a time.
    # The threading prefetch in _ShardedIterableDataset overlaps IO with GPU compute.
    # Multiple workers would stagger their reloads and cause simultaneous IO bursts.
    kwargs = dict(pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, batch_size=batch_size, num_workers=0, **kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=2, persistent_workers=True, **kwargs)

    return train_loader, val_loader


def evaluate(model: torch.nn.Module, val_loader: DataLoader, device: torch.device) -> float:
    """
    Mean cross-entropy over the validation set (slot + gimmick heads).
    Lower is better. Temporarily sets model to eval mode.
    """
    model.train(False)
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for states, slots, gimmicks in val_loader:
            states   = states.to(device)
            slots    = slots.to(device)
            gimmicks = gimmicks.to(device)
            slot_logits, gimmick_logits = model(states)
            loss = (F.cross_entropy(slot_logits, slots)
                    + F.cross_entropy(gimmick_logits, gimmicks))
            total_loss += loss.item() * len(slots)
            n += len(slots)
    model.train(True)
    return total_loss / n if n > 0 else float("inf")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    _limit = 0
    for _arg in sys.argv:
        if _arg.startswith("--limit="):
            _limit = int(_arg.split("=", 1)[1])
    build_cache(force="--force" in sys.argv, limit=_limit)
