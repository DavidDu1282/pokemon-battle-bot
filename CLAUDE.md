# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All scripts and tests run via Docker Compose. Do not invoke Python directly — use these patterns:

```bash
# Start all services
docker-compose up -d --build

# Run all tests
docker-compose run --rm pokemon-bot pytest

# Run a specific test file
docker-compose run --rm pokemon-bot pytest tests/test_log_parser_perspectives.py

# Run a specific test function
docker-compose run --rm pokemon-bot pytest tests/test_pokemon_ai_utils.py::test_function_name

# Run RL training
docker-compose run --rm pokemon-bot python pokemon_ai/scripts/train.py

# Download replays
docker-compose run --rm pokemon-bot python data_processing/replay_downloader/main.py --format gen9ou --count 1000 --rating 1500

# Shell into the container
docker-compose exec pokemon-bot bash
```

Install dependencies (outside Docker, for local dev):
```bash
pip install -e .
```

## Architecture Overview

### Two Separate Training Paradigms

**1. Reinforcement Learning (PPO)** — `pokemon_ai/scripts/train.py`
- Connects to a local Pokemon Showdown server (`ws://localhost:8000/showdown/websocket`)
- Uses curriculum: Random → Self-play iterations → HeuristicBotV2
- Checkpoints saved to `checkpoints/`, curriculum snapshots to `checkpoints/self_play_curriculum_snapshots/`
- Rebase mechanism: if win rate drops below 30%, loads best prior snapshot and resets optimizer

**2. Behavioral Cloning (BC)** — `data_processing/behavioral_cloning/`
- Trains `BehavioralCloningModel` (wraps `PokemonActionTransformer`) on human replay data
- Data pipeline: download replays → parse logs → extract (state, action) pairs → train
- Parsed replays stored in `data/parsed_replays/` as JSON; BC cache in `data/bc_cache/`

### Data Flow: Replay → Model Input

```
Raw replay log
  └─► data_processing/log_parser/parser.py
        Outputs: FullParsedState { p1_state, p2_state, field_state }
        Each state has: team dict, side_conditions, hazards
  └─► pokemon_ai/utils/features_extractor.py  (extract_features_unified)
        Handles both poke-env Battle objects AND FullParsedState dicts
        Outputs: structured dict keyed by token type
            { p1_active, p1_bench (list), p2_active, p2_bench (list),
              p1_side, p2_side, field, request }
  └─► pokemon_ai/processors/input_processor.py  (GameStateInputProcessor)
        Orchestrates ModularFeatureProcessor instances per token type
        Outputs: [1, MAX_SEQ_LEN=64, D_MODEL=256] tensor
  └─► pokemon_ai/models/transformer.py  (PokemonActionTransformer)
        6-layer transformer encoder, D_MODEL=256, N_HEAD=8, DIM_FF=1024
```

### Token Sequence Structure (64 tokens total)

```
p1_active (1) | p1_bench (5) | p2_active (1) | p2_bench (5) |
p1_side (1) | p2_side (1) | field (1) | request (1) | padding (48)
```

### Key Abstraction: ModularFeatureProcessor

Each token type gets its own `ModularFeatureProcessor` instance (defined in `pokemon_ai/processors/`). Each processor combines:
- **CategoricalProcessor**: embeds IDs (species, item, ability, types, status, moves) via `nn.Embedding`
- **NumericalProcessor**: processes scalar/vector features (HP fraction, stat boosts, effects flags)
- Final projection to `D_MODEL=256` with LayerNorm

All Pokemon tokens share a single `CategoricalProcessor` instance (shared embedding tables) to avoid duplicating massive embedding tables across 12 Pokemon slots.

### Configuration Hub: `pokemon_ai/config/settings.py`

Single source of truth for all hyperparameters and feature key lists:
- `D_MODEL=256`, `N_HEAD=8`, `NUM_ENCODER_LAYERS=6`, `MAX_SEQ_LEN=64`
- `ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS` — keys used for active Pokemon features (includes effect flags)
- `BENCH_POKEMON_NUMERICAL_FEATURE_KEYS` — subset excluding volatile/battle-only effects
- `SIDE_CONDITION_KEYS`, `FIELD_AND_WEATHER_PROCESSING_MAP`, `REQUEST_PROCESSING_MAP`
- Vocabulary size constants (`NUM_POKEMON_FORMS`, `NUM_ITEMS`, etc.) come from `pokemon_ai/utils/utils.py`

Adding a new feature: add the key to the appropriate list in `settings.py`; the processors pick it up automatically.

### Autoresearch Harness (`autoresearch/`)

A separate autonomous ML experimentation framework with its own `pyproject.toml`. Contains:
- `prepare.py` — **do not modify**; fixed data prep, tokenizer, eval metric (`evaluate_bpb`)
- `train.py` — the only file modified during experiments; model + optimizer + training loop
- `program.md` — instructions for autonomous experiment loop

The harness runs 5-minute training sessions, measures `val_bpb`, and keeps changes that improve it via a git commit/reset loop. It is currently adapted for LLM research (BPE tokenized text) and is a candidate for adaptation to Pokémon move prediction (Phase 1 goal: behavioral cloning from human replays).

### Perspective-Aware Parsing

The log parser produces three perspectives per replay:
- `p1_perspective`: full knowledge of own team from team preview; opponent revealed incrementally
- `p2_perspective`: symmetric
- `observer_perspective`: full information for both sides

This mirrors real battle information asymmetry. BC training should use `p1_perspective` or `p2_perspective`, not `observer_perspective`.
