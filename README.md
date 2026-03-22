# Pokemon Battle Bot

A sophisticated AI system for Pokemon battles using reinforcement learning and behavioral cloning.

## Project Structure

This project has been reorganized for better modularity and clarity:

```
pokemon_battle_bot/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── pokemon_ai/                    # Main AI package
│   ├── agents/                   # RL agents and bot implementations
│   │   ├── rl_agent.py          # Transformer-based RL agent
│   │   ├── heuristic_bot.py     # Basic heuristic bot
│   │   └── heuristic_bot_v2.py  # Advanced heuristic bot
│   ├── models/                   # Neural network models
│   │   └── transformer.py       # PokemonActionTransformer
│   ├── processors/               # Data processing
│   │   └── input_processor.py   # GameStateInputProcessor
│   ├── training/                 # Training logic
│   │   └── ppo_trainer.py       # PPO trainer for RL
│   ├── config/                   # Configuration
│   │   └── settings.py          # Training hyperparameters
│   ├── utils/                    # Utilities
│   │   ├── utils.py             # General utilities and mappings
│   │   ├── battle_utils.py      # Battle-specific utilities
│   │   ├── damage_calculator.py # Damage calculation
│   │   ├── reward_calculator.py # Reward calculation
│   │   └── features_extractor.py# Feature extraction
│   └── scripts/                  # Training and execution scripts
│       ├── train.py             # Main training script
│       ├── test_bot.py          # Bot testing script
│       └── quickstart.py        # Getting started examples
│
├── data_processing/              # Data collection and processing
│   ├── replay_downloader/        # Download replays from Pokemon Showdown
│   │   ├── main.py              # Main downloader script
│   │   ├── utils.py             # Downloader utilities
│   │   ├── process_replays.py   # Process downloaded replays
│   │   └── WEB-API.md           # API documentation
│   ├── log_parser/               # Parse replay logs
│   │   └── parser.py            # Log parsing with perspective-aware data
│   └── behavioral_cloning/       # Behavioral cloning pipeline
│       ├── dataset.py           # Dataset handling for BC
│       └── trainer.py           # BC training logic
│
├── experiments/                  # Notebooks and experimental code
│   ├── quickstart.ipynb         # Interactive examples
│   └── analysis/                # Data analysis notebooks
│
├── tests/                        # Test files
│   ├── test_pokemon_ai_utils.py
│   ├── test_input_pipeline*.py
│   └── test_log_parser_perspectives.py
│
├── checkpoints/                  # Model checkpoints
├── data/                         # Raw and processed data
├── logs/                         # Training logs
│
└── artifacts/                    # Generated artifacts
    ├── behavioral_cloning_model.pth
    ├── vocab.pkl
    └── replay_parser.py          # Legacy code
```

## Components

### 1. Pokemon AI Package (`pokemon_ai/`)

The main AI package containing all the core components for training and running Pokemon battle AI:

- **Agents**: Different bot implementations including RL agents and heuristic bots
- **Models**: Neural network architectures (PokemonActionTransformer)
- **Training**: PPO trainer for reinforcement learning
- **Processors**: State processing and feature extraction
- **Utils**: Battle utilities, damage calculation, and mappings

### 2. Data Processing (`data_processing/`)

Complete pipeline for collecting and processing Pokemon battle data:

- **Replay Downloader**: Downloads replays from Pokemon Showdown API
- **Log Parser**: Parses replay logs with perspective-aware state extraction
- **Behavioral Cloning**: Dataset and training utilities for BC from human data

### 3. Training Approaches

#### Reinforcement Learning (PPO)
- Self-play curriculum with progressive difficulty
- Battles against RandomPlayer → Self-play iterations → HeuristicBot
- Automatic rebalancing and curriculum advancement

#### Behavioral Cloning
- Train on human replay data with perspective-aware parsing
- Player-specific information asymmetry (own team fully known, opponent revealed incrementally)
- Supervised learning to mimic human decision-making

## Quick Start

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Basic Training
```bash
# Start RL training with curriculum learning
python pokemon_ai/scripts/train.py

# Test a bot against random opponent
python pokemon_ai/scripts/test_bot.py
```

### 3. Data Collection for Behavioral Cloning
```bash
# Download replays from Pokemon Showdown
python data_processing/replay_downloader/main.py --format gen9ou --count 1000 --rating 1500

# Test log parser on downloaded data
python tests/test_log_parser_perspectives.py
```

### 4. Behavioral Cloning Training
```python
from data_processing.behavioral_cloning.dataset import create_dataloader
from data_processing.behavioral_cloning.trainer import BehavioralCloningTrainer
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.processors.input_processor import GameStateInputProcessor

# Create model and trainer
model = PokemonActionTransformer(...)
processor = GameStateInputProcessor(...)
trainer = BehavioralCloningTrainer(model, processor, device)

# Load data and train
dataloader = create_dataloader(data_files, perspective="p1_perspective")
trainer.train(dataloader, num_epochs=50)
```

## Key Features

### Advanced Log Parsing
- **Perspective-Aware Parsing**: Each player has complete information about their own team from team preview, but only sees opponent information as it's revealed
- **Complete State Tracking**: Tracks moves, items, abilities, status conditions, stat boosts, field effects
- **Three Perspectives**: p1_perspective, p2_perspective, observer_perspective for different training scenarios

### Curriculum Learning
- Progressive difficulty: Random → Self-play → Heuristic opponents
- Automatic advancement based on win rate thresholds
- Rebalancing mechanisms for failed stages

### Behavioral Cloning Pipeline
- Parse human replay data into (state, action) pairs
- Perspective-aware training data generation
- Integration with existing transformer architecture

## Configuration

Key configuration files:
- `pokemon_ai/config/settings.py`: Model hyperparameters and training settings
- `data_processing/replay_downloader/main.py`: Data collection settings
- `pokemon_ai/scripts/train.py`: Training loop configuration

## Testing

Run tests to verify the setup:
```bash
python -m pytest tests/
```

## Development

The project uses a modular structure for easy development and testing:
- Each component has clear responsibilities
- Import paths follow the package structure
- Configuration is centralized
- Comprehensive testing infrastructure

For more detailed examples, see the files in `experiments/` directory. 