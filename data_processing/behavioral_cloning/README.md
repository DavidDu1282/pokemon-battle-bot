# Behavioral Cloning for Pokémon Battle AI

This directory contains the implementation of behavioral cloning training for the Pokémon battle AI, which learns to predict human player actions from parsed replay data.

## Overview

The behavioral cloning pipeline consists of:
1. **Log Parser** (`data_processing/log_parser/parser.py`): Parses raw Pokémon Showdown logs into state-action pairs
2. **State Converter** (`state_converter.py`): Converts parsed states to tensors compatible with the model
3. **Dataset** (`dataset.py`): PyTorch dataset for loading and batching training data
4. **Trainer** (`trainer.py`): Training loop for the behavioral cloning model
5. **Training Script** (`train_bc.py`): Main script that orchestrates the entire pipeline

## Action Space Structure

The model uses a **slot-based action representation** rather than unique vocabulary items:

### Base Actions (NUM_BASE_ACTIONS = 9)
- `move_1`, `move_2`, `move_3`, `move_4`: Four move slots
- `switch_1`, `switch_2`, `switch_3`, `switch_4`, `switch_5`: Five switch slots

### Gimmick Actions (Separate Classification Heads)
- **Mega Evolution**: Binary (yes/no) - `NUM_GIMMICK_CHOICES = 2`
- **Z-Move**: Binary (yes/no)
- **Dynamax**: Binary (yes/no) 
- **Terastallization**: Binary (yes/no) + Tera type selection

## Current Implementation Status

### ✅ Implemented
- Log parsing with perspective-aware state tracking
- Action mapping to slot-based representation
- Correct action space size (9 base actions)
- MongoDB caching for parsed data
- Basic training pipeline

### ⚠️ Current Limitations
1. **Slot Mapping**: Actions are currently mapped to slots using hashing, not actual game context
2. **Gimmick Extraction**: Tera/mega/Z-move flags are not extracted from actions yet
3. **Action Masking**: No masking for unavailable actions during training
4. **State Context**: Move/switch slot mapping doesn't consider actual team composition

### 🔄 Future Improvements
1. **Context-Aware Slot Mapping**: Use actual team state to determine correct slots
2. **Gimmick Training**: Extract and train on gimmick usage patterns
3. **Action Masking**: Implement proper action masking based on available moves/switches
4. **Multi-Head Training**: Train base actions and gimmicks jointly
5. **Perspective Balancing**: Balance training data across different player perspectives

## Usage

```bash
# Run behavioral cloning training
docker-compose run --rm pokemon-bot python data_processing/behavioral_cloning/train_bc.py

# Test the pipeline
docker-compose run --rm pokemon-bot python data_processing/behavioral_cloning/test_bc_pipeline.py
```

## Data Flow

1. **MongoDB** → Contains raw replay logs
2. **Log Parser** → Extracts (state, action) pairs with perspective awareness
3. **State Converter** → Converts states to model-compatible tensors
4. **Dataset** → Batches data for training
5. **Trainer** → Trains transformer model with cross-entropy loss
6. **Model** → Outputs action predictions for base actions and gimmicks 