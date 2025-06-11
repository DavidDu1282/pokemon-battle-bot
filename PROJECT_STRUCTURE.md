# Pokemon Battle Bot - Project Structure

## New Proposed Structure

```
pokemon_battle_bot/
├── README.md
├── requirements.txt
├── pyproject.toml
├── .gitignore
│
├── pokemon_ai/                    # Main AI package
│   ├── __init__.py
│   ├── agents/                   # RL agents and bot implementations
│   │   ├── __init__.py
│   │   ├── rl_agent.py
│   │   ├── heuristic_bot.py      # moved from root
│   │   └── heuristic_bot_v2.py   # moved from root
│   ├── models/                   # Neural network models
│   │   ├── __init__.py
│   │   └── transformer.py
│   ├── processors/               # Data processing
│   │   ├── __init__.py
│   │   └── input_processor.py
│   ├── training/                 # Training logic
│   │   ├── __init__.py
│   │   └── ppo_trainer.py
│   ├── config/                   # Configuration files
│   │   ├── __init__.py
│   │   └── settings.py
│   ├── utils/                    # General utilities
│   │   ├── __init__.py
│   │   └── battle_utils.py
│   └── scripts/                  # Training and execution scripts
│       ├── __init__.py
│       ├── train.py
│       ├── test_bot.py           # moved from root
│       └── quickstart.py         # moved from root
│
├── data_processing/              # Data collection and processing
│   ├── __init__.py
│   ├── replay_downloader/        # renamed from battle_replay_downloader
│   │   ├── __init__.py
│   │   ├── main.py
│   │   ├── utils.py
│   │   ├── process_replays.py
│   │   └── WEB-API.md
│   ├── log_parser/               # extracted from replay_downloader
│   │   ├── __init__.py
│   │   └── parser.py             # renamed from log_parser.py
│   └── behavioral_cloning/       # new module for BC-specific code
│       ├── __init__.py
│       ├── dataset.py            # new file for BC dataset handling
│       └── trainer.py            # new file for BC training
│
├── experiments/                  # Notebooks and experimental code
│   ├── __init__.py
│   ├── quickstart.ipynb
│   └── analysis/                 # for data analysis notebooks
│
├── tests/                        # Test files
│   ├── __init__.py
│   ├── test_pokemon_ai_utils.py
│   ├── test_input_pipeline.py
│   ├── test_input_pipeline_edge_cases.py
│   ├── test_input_pipeline_integration.py
│   └── test_log_parser_perspectives.py
│
├── checkpoints/                  # Model checkpoints
├── data/                         # Raw and processed data
├── logs/                         # Training logs
│
└── artifacts/                    # Generated artifacts (models, vocabularies)
    ├── behavioral_cloning_model.pth
    ├── vocab.pkl
    └── replay_parser.py          # legacy, consider removing
```

## Key Changes:
1. **Moved scattered root files** into appropriate packages
2. **Separated data processing** from AI training logic  
3. **Created behavioral cloning module** for the new BC training pipeline
4. **Organized experiments** separately from production code
5. **Clear separation** between different functional areas
6. **Consistent package structure** with proper `__init__.py` files 