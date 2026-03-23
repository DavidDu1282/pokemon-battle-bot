"""
Worker module for pokemon_prepare.py parallel parsing.

Lives in a separate file so spawned subprocesses never import torch
(which causes concurrent DLL load crashes on Windows).
"""
import sys
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))


def _normalize(s) -> str:
    if not s:
        return ""
    return s.lower().replace("-", "").replace(" ", "")


NUM_SLOTS = 9  # 4 moves + 5 switches; must match pokemon_prepare.py


def _get_action_options(state_dict: dict, perspective: str):
    player_state = state_dict.get(f"{perspective}_state") or {}
    team = player_state.get("team") or {}
    moves = []
    bench_species = []
    for species, poke in team.items():
        if poke.get("active", False):
            moves = poke.get("moves", [])
        else:
            bench_species.append(species)
    # Lead selection: no active pokemon yet (all 6 in bench). State is malformed — skip.
    if len(bench_species) > 5:
        return [], []
    return moves, bench_species


def _action_to_slot(action: dict, state_dict: dict, perspective: str) -> int:
    moves, bench_species = _get_action_options(state_dict, perspective)
    action_type = action.get("type", "")
    try:
        if action_type == "move":
            target = _normalize(action.get("move", ""))
            slot = [_normalize(m) for m in moves].index(target)
        elif action_type in ("switch", "tera"):
            target = _normalize(action.get("species", ""))
            slot = [_normalize(s) for s in bench_species].index(target) + 4
        else:
            return -1
    except (ValueError, IndexError):
        return -1
    return slot if slot < NUM_SLOTS else -1


def _shuffle_moves(state_dict: dict) -> None:
    """Shuffle move lists in-place for all pokemon in both perspectives.

    Randomizing move order removes position bias (slot 0 overrepresented due to
    consistent Python set hash ordering). Both _action_to_slot and the feature
    extractor receive the same shuffled list, so slot label and input tensor stay aligned.
    """
    import random
    for side_key in ("p1_state", "p2_state"):
        side = state_dict.get(side_key) or {}
        for poke in side.get("team", {}).values():
            moves = poke.get("moves")
            if moves is not None:
                padded = list(moves) + [""] * (4 - len(moves))
                random.shuffle(padded)
                poke["moves"] = padded


def parse_doc_batch(doc_logs: list) -> tuple:
    """Parse a batch of replay logs into (state_dict, slot, gimmick) triples.

    No torch imports — safe for concurrent subprocess spawning on Windows.
    Returns (pairs, skips, examples).
    """
    from data_processing.log_parser.parser import parse_replay_to_perspective_datasets

    pairs = []
    skips = {"parse_error": 0, "to_dict_error": 0, "lead_selection": 0, "slot_not_found": 0}
    examples = {}

    for log in doc_logs:
        try:
            parsed = parse_replay_to_perspective_datasets(log)
        except Exception as e:
            skips["parse_error"] += 1
            if "parse_error" not in examples:
                examples["parse_error"] = f"{type(e).__name__}: {e}"
            continue

        for perspective, key in [("p1", "p1_perspective"), ("p2", "p2_perspective")]:
            for state_obj, action_dict in parsed.get(key, []):
                try:
                    state_dict = state_obj.to_dict()
                except Exception as e:
                    skips["to_dict_error"] += 1
                    if "to_dict_error" not in examples:
                        examples["to_dict_error"] = f"{type(e).__name__}: {e}"
                    continue

                _shuffle_moves(state_dict)
                moves, bench = _get_action_options(state_dict, perspective)
                if not moves and not bench:
                    skips["lead_selection"] += 1
                    continue
                slot = _action_to_slot(action_dict, state_dict, perspective)
                if slot < 0:
                    skips["slot_not_found"] += 1
                    if "slot_not_found" not in examples:
                        examples["slot_not_found"] = str(action_dict)
                    continue

                pairs.append((state_dict, slot, 0))  # gimmick always 0 for now

    return pairs, skips, examples
