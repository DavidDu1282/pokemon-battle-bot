"""
Debug script: parse one replay and print every (state, action, slot) triple.

Usage:
    # First replay in MongoDB:
    docker-compose run --rm pokemon-bot python autoresearch/debug_parse.py

    # Specific replay by _id:
    docker-compose run --rm pokemon-bot python autoresearch/debug_parse.py --id <mongo_id>

    # Specific perspective only:
    docker-compose run --rm pokemon-bot python autoresearch/debug_parse.py --perspective p1
"""
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from autoresearch.pokemon_worker import (
    _normalize, _get_action_options, _action_to_slot, NUM_SLOTS
)
from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from data_processing.replay_downloader.utils import get_mongo_collection


def debug_replay(log: str, perspective_filter: str | None = None):
    parsed = parse_replay_to_perspective_datasets(log)

    for perspective, key in [("p1", "p1_perspective"), ("p2", "p2_perspective")]:
        if perspective_filter and perspective != perspective_filter:
            continue

        dataset = parsed.get(key, [])
        print(f"\n{'='*60}")
        print(f"  {key}: {len(dataset)} samples")
        print(f"{'='*60}")

        for i, (state_obj, action_dict) in enumerate(dataset):
            state_dict = state_obj.to_dict()
            player_state = state_dict.get(f"{perspective}_state", {})
            team = player_state.get("team", {})

            active_species = next((s for s, p in team.items() if p.get("active")), None)
            active_moves = team[active_species].get("moves", []) if active_species else []
            bench = [s for s, p in team.items() if not p.get("active")]

            moves_from_opts, bench_from_opts = _get_action_options(state_dict, perspective)
            slot = _action_to_slot(action_dict, state_dict, perspective)

            status = "OK" if 0 <= slot < NUM_SLOTS else "SKIP"
            print(f"\n[{i:3d}] {status} | action={action_dict}")
            print(f"      active={active_species}  moves={active_moves}")
            print(f"      bench={bench}")
            print(f"      opts_moves={moves_from_opts}  opts_bench={bench_from_opts}")
            print(f"      slot={slot}")
            if status == "SKIP":
                if len(bench) > 5:
                    print(f"      REASON: lead selection (bench has {len(bench)} pokemon, no active)")
                elif slot < 0:
                    print(f"      REASON: target not found in moves/bench")
                else:
                    print(f"      REASON: slot {slot} >= NUM_SLOTS {NUM_SLOTS}")


def main():
    args = sys.argv[1:]
    replay_id = None
    perspective_filter = None

    i = 0
    while i < len(args):
        if args[i] == "--id" and i + 1 < len(args):
            replay_id = args[i + 1]; i += 2
        elif args[i] == "--perspective" and i + 1 < len(args):
            perspective_filter = args[i + 1]; i += 2
        else:
            i += 1

    collection = get_mongo_collection()
    if collection is None:
        raise ConnectionError("Failed to connect to MongoDB.")

    if replay_id:
        doc = collection.find_one({"_id": replay_id})
        if doc is None:
            # fallback: try the 'id' field
            doc = collection.find_one({"id": replay_id})
        if doc is None:
            print(f"No document found with _id or id = {replay_id!r}")
            return
    else:
        doc = collection.find_one({"log": {"$exists": True, "$ne": None}})
        if doc is None:
            print("No replays found in MongoDB.")
            return

    print(f"Replay _id: {doc['_id']}")
    debug_replay(doc["log"], perspective_filter)


if __name__ == "__main__":
    main()
