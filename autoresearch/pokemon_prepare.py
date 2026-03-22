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
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

# Make pokemon_ai importable — lazy, only triggered when build_cache() runs
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_PROJECT_ROOT))

# ---------------------------------------------------------------------------
# Public constants (imported by pokemon_train.py)
# ---------------------------------------------------------------------------

TIME_BUDGET = 1800           # 30 minutes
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
SHARD_SIZE = 50_000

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

def build_cache(force: bool = False) -> None:
    """
    Convert all MongoDB replays to pre-computed bfloat16 state tensors.
    Writes sharded .pt files to CACHE_DIR.

    Must be run in the main project venv (poke-env required).
    """
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    meta_path = CACHE_DIR / "meta.json"

    if not force and meta_path.exists():
        print(f"Cache already exists at {CACHE_DIR}. Pass --force to rebuild.")
        return

    from data_processing.replay_downloader.utils import get_mongo_collection
    from pokemon_ai.processors.input_processor import GameStateInputProcessor

    collection = get_mongo_collection()
    if collection is None:
        raise ConnectionError("Failed to connect to MongoDB.")

    docs = list(collection.find({"log": {"$exists": True, "$ne": None}}))
    print(f"Found {len(docs)} replay documents in MongoDB.")

    # Workers do pure-Python parsing only (no torch), so we can use all cores safely.
    # Tensor inference happens in the main process on a single shared model instance.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    processor = GameStateInputProcessor(d_model=D_MODEL, max_seq_len=SEQ_LEN).to(device)
    processor.train(False)

    n_workers = os.cpu_count() or 4
    batch_size = 100
    batches = [
        [doc["log"] for doc in docs[i:i + batch_size]]
        for i in range(0, len(docs), batch_size)
    ]
    print(f"Parsing in {len(batches)} batches of {batch_size} across {n_workers} workers "
          f"(inference on {device} in main process)...")

    shard_idx = 0
    buf_states, buf_slots, buf_gimmicks = [], [], []
    total_written = 0
    skip_totals = {"parse_error": 0, "to_dict_error": 0, "slot_not_found": 0, "processor_error": 0}
    skip_examples = {}
    replays_done = 0
    t0 = time.time()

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
        futures = {executor.submit(_parse_doc_batch, batch): len(batch) for batch in batches}

        for future in as_completed(futures):
            n_docs = futures[future]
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
                    try:
                        with torch.no_grad():
                            tensor = processor(state_dict, device=device)
                        buf_states.append(tensor.squeeze(0).bfloat16().cpu())
                        buf_slots.append(slot)
                        buf_gimmicks.append(gimmick)
                        if len(buf_states) >= SHARD_SIZE:
                            _flush_shard()
                    except Exception as e:
                        skip_totals["processor_error"] += 1
                        if "processor_error" not in skip_examples:
                            import traceback
                            skip_examples["processor_error"] = f"{type(e).__name__}: {e}\n{traceback.format_exc()[-300:]}"

            total_skipped = sum(skip_totals.values())
            elapsed = time.time() - t0
            print(f"  Replays: {replays_done}/{len(docs)} | "
                  f"Cached: {total_written + len(buf_states)} | "
                  f"Skipped: {total_skipped} "
                  f"(parse={skip_totals['parse_error']} to_dict={skip_totals['to_dict_error']} "
                  f"slot={skip_totals['slot_not_found']} proc={skip_totals['processor_error']}) | "
                  f"{elapsed:.0f}s")

    _flush_shard()  # final partial shard

    meta = {
        "num_shards": shard_idx,
        "total_samples": total_written,
        "d_model": D_MODEL,
        "seq_len": SEQ_LEN,
        "num_slots": NUM_SLOTS,
        "num_gimmicks": NUM_GIMMICKS,
    }
    meta_path.write_text(json.dumps(meta, indent=2))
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
    """All shards pre-loaded into RAM for O(1) shuffled access."""

    def __init__(self, states: torch.Tensor, slots: torch.Tensor, gimmicks: torch.Tensor):
        self.states = states      # [N, SEQ_LEN, D_MODEL] bfloat16
        self.slots = slots        # [N] long
        self.gimmicks = gimmicks  # [N] long

    def __len__(self):
        return len(self.slots)

    def __getitem__(self, idx):
        return (
            self.states[idx].float(),  # bfloat16 → float32 at access time
            self.slots[idx],
            self.gimmicks[idx],
        )


def get_loaders(batch_size: int = 256, val_frac: float = 0.1):
    """Loads all shards, splits train/val, returns (train_loader, val_loader)."""
    meta_path = CACHE_DIR / "meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"Cache not found at {CACHE_DIR}. Run: python autoresearch/pokemon_prepare.py"
        )
    meta = json.loads(meta_path.read_text())

    all_states, all_slots, all_gimmicks = [], [], []
    for i in range(meta["num_shards"]):
        shard = torch.load(CACHE_DIR / f"shard_{i:04d}.pt", weights_only=True)
        all_states.append(shard["states"])
        all_slots.append(shard["slots"])
        all_gimmicks.append(shard["gimmicks"])

    states = torch.cat(all_states)
    slots = torch.cat(all_slots)
    gimmicks = torch.cat(all_gimmicks)

    perm = torch.randperm(len(slots))
    states, slots, gimmicks = states[perm], slots[perm], gimmicks[perm]

    n_val = max(1, int(len(slots) * val_frac))
    n_train = len(slots) - n_val

    train_ds = _PokemonDataset(states[:n_train], slots[:n_train], gimmicks[:n_train])
    val_ds   = _PokemonDataset(states[n_train:], slots[n_train:], gimmicks[n_train:])

    kwargs = dict(num_workers=0, pin_memory=torch.cuda.is_available())
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  **kwargs)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, **kwargs)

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
    build_cache(force="--force" in sys.argv)
