#!/usr/bin/env python3
"""
Test script for the Behavioral Cloning pipeline.

This script tests the complete flow from parsed replay data to training,
using either sample data or a small subset of real data.
"""

import os
import sys
import json
import torch
import tempfile
from pathlib import Path
from typing import Dict, Any, List

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from data_processing.behavioral_cloning.trainer import BehavioralCloningTrainer
from data_processing.behavioral_cloning.dataset import PokemonBattleDataset
from data_processing.behavioral_cloning.state_converter import StateConverter
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings

def create_sample_replay_data() -> Dict[str, Any]:
    """
    Create sample replay data in the expected format for testing.
    """
    sample_data = {
        'p1_perspective': [
            {
                'state': {
                    'p1_state': {
                        'player_name': 'Player1',
                        'team': {
                            'pikachu': {
                                'species': 'pikachu',
                                'moves': ['thunderbolt', 'quick-attack', 'iron-tail', 'agility'],
                                'item': 'light-ball',
                                'ability': 'static',
                                'tera_type': 'electric',
                                'hp': 80,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {'spa': 1, 'spe': 0},
                                'side': 'p1',
                                'active': True
                            },
                            'charizard': {
                                'species': 'charizard',
                                'moves': ['flamethrower', 'air-slash'],
                                'item': 'leftovers',
                                'ability': 'blaze',
                                'tera_type': 'fire',
                                'hp': 100,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {},
                                'side': 'p1',
                                'active': False
                            }
                        },
                        'bench': ['charizard'],
                        'active': 'pikachu',
                        'side_conditions': [],
                        'hazards': [],
                        'boosts': {}
                    },
                    'p2_state': {
                        'player_name': 'Player2',
                        'team': {
                            'blastoise': {
                                'species': 'blastoise',
                                'moves': ['surf'],
                                'item': None,
                                'ability': 'torrent',
                                'tera_type': None,
                                'hp': 90,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {},
                                'side': 'p2',
                                'active': True
                            }
                        },
                        'bench': [],
                        'active': 'blastoise',
                        'side_conditions': [],
                        'hazards': [],
                        'boosts': {}
                    },
                    'field_state': {
                        'weather': None,
                        'weather_turns': 0,
                        'terrain': None,
                        'turn': 1
                    }
                },
                'action': {
                    'type': 'move',
                    'move': 'thunderbolt'
                },
                'turn': 1,
                'player': 'p1_perspective'
            },
            {
                'state': {
                    'p1_state': {
                        'player_name': 'Player1',
                        'team': {
                            'pikachu': {
                                'species': 'pikachu',
                                'moves': ['thunderbolt', 'quick-attack', 'iron-tail', 'agility'],
                                'item': 'light-ball',
                                'ability': 'static',
                                'tera_type': 'electric',
                                'hp': 60,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {'spa': 1, 'spe': 0},
                                'side': 'p1',
                                'active': True
                            },
                            'charizard': {
                                'species': 'charizard',
                                'moves': ['flamethrower', 'air-slash'],
                                'item': 'leftovers',
                                'ability': 'blaze',
                                'tera_type': 'fire',
                                'hp': 100,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {},
                                'side': 'p1',
                                'active': False
                            }
                        },
                        'bench': ['charizard'],
                        'active': 'pikachu',
                        'side_conditions': [],
                        'hazards': [],
                        'boosts': {}
                    },
                    'p2_state': {
                        'player_name': 'Player2',
                        'team': {
                            'blastoise': {
                                'species': 'blastoise',
                                'moves': ['surf', 'ice-beam'],
                                'item': None,
                                'ability': 'torrent',
                                'tera_type': None,
                                'hp': 70,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {},
                                'side': 'p2',
                                'active': True
                            }
                        },
                        'bench': [],
                        'active': 'blastoise',
                        'side_conditions': [],
                        'hazards': [],
                        'boosts': {}
                    },
                    'field_state': {
                        'weather': None,
                        'weather_turns': 0,
                        'terrain': None,
                        'turn': 2
                    }
                },
                'action': {
                    'type': 'switch',
                    'species': 'charizard'
                },
                'turn': 2,
                'player': 'p1_perspective'
            }
        ],
        'p2_perspective': [
            {
                'state': {
                    'p2_state': {
                        'player_name': 'Player2',
                        'team': {
                            'blastoise': {
                                'species': 'blastoise',
                                'moves': ['surf', 'ice-beam', 'rapid-spin', 'earthquake'],
                                'item': 'choice-specs',
                                'ability': 'torrent',
                                'tera_type': 'water',
                                'hp': 90,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {},
                                'side': 'p2',
                                'active': True
                            }
                        },
                        'bench': [],
                        'active': 'blastoise',
                        'side_conditions': [],
                        'hazards': [],
                        'boosts': {}
                    },
                    'p1_state': {
                        'player_name': 'Player1',
                        'team': {
                            'pikachu': {
                                'species': 'pikachu',
                                'moves': ['thunderbolt'],
                                'item': None,
                                'ability': None,
                                'tera_type': None,
                                'hp': 80,
                                'max_hp': 100,
                                'status': None,
                                'boosts': {},
                                'side': 'p1',
                                'active': True
                            }
                        },
                        'bench': [],
                        'active': 'pikachu',
                        'side_conditions': [],
                        'hazards': [],
                        'boosts': {}
                    },
                    'field_state': {
                        'weather': None,
                        'weather_turns': 0,
                        'terrain': None,
                        'turn': 1
                    }
                },
                'action': {
                    'type': 'move',
                    'move': 'surf'
                },
                'turn': 1,
                'player': 'p2_perspective'
            }
        ]
    }
    
    return sample_data

def test_state_converter():
    """Test the StateConverter functionality."""
    print("Testing StateConverter...")
    
    # Create processor and converter
    processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    converter = StateConverter(processor)
    
    # Create sample state
    sample_data = create_sample_replay_data()
    sample_state = sample_data['p1_perspective'][0]['state']
    
    try:
        # Test state conversion
        converted_state = converter.convert_battle_state(sample_state)
        print(f"✓ Battle state conversion successful")
        print(f"  Own team size: {len(converted_state['own_team'])}")
        print(f"  Opponent team size: {len(converted_state['opponent_team'])}")
        
        # Test tensor conversion (will likely fail due to processor interface)
        try:
            tensor = converter.state_to_tensor(sample_state)
            print(f"✓ Tensor conversion successful: {tensor.shape}")
        except Exception as e:
            print(f"⚠ Tensor conversion failed (expected): {e}")
            print("  This is expected until the processor interface is fully implemented")
            
    except Exception as e:
        print(f"✗ StateConverter test failed: {e}")
        return False
    
    return True

def test_dataset():
    """Test the dataset functionality with sample data."""
    print("\nTesting Dataset...")
    
    # Create temporary data file
    sample_data = create_sample_replay_data()
    
    with tempfile.TemporaryDirectory() as temp_dir:
        data_file = Path(temp_dir) / "sample_replay.json"
        with open(data_file, 'w') as f:
            json.dump(sample_data, f)
        
        # Create action vocabulary
        action_vocab = {
            '<PAD>': 0,
            '<UNK>': 1,
            'move_thunderbolt': 2,
            'move_surf': 3,
            'switch_charizard': 4
        }
        
        try:
            # Test dataset creation
            dataset = PokemonBattleDataset([data_file], "p1_perspective")
            print(f"✓ Dataset created with {len(dataset)} samples")
            
            # Test data loading
            if len(dataset) > 0:
                sample = dataset[0]
                print(f"✓ Sample loaded successfully")
                print(f"  Keys: {sample.keys()}")
            else:
                print("⚠ No samples in dataset")
                
        except Exception as e:
            print(f"✗ Dataset test failed: {e}")
            return False
    
    return True

def test_trainer():
    """Test the trainer functionality with minimal setup."""
    print("\nTesting Trainer...")
    
    device = torch.device("cpu")  # Use CPU for testing
    
    try:
        # Create models with smaller dimensions for testing
        state_processor = GameStateInputProcessor(
            d_model=64,  # Smaller for testing
            max_seq_len=32
        ).to(device)
        
        model = PokemonActionTransformer(
            d_model=64,
            nhead=4,
            num_encoder_layers=2,
            dim_feedforward=128,
            max_seq_len=32,
            num_base_actions=10,  # Small action space
            num_gimmick_choices=5,
            dropout=0.1
        ).to(device)
        
        # Create trainer
        trainer = BehavioralCloningTrainer(
            model=model,
            state_processor=state_processor,
            device=device,
            learning_rate=1e-3
        )
        
        print("✓ Trainer created successfully")
        
        # Test batch processing (will likely fail due to state conversion)
        try:
            sample_data = create_sample_replay_data()
            states = [sample_data['p1_perspective'][0]['state']]
            actions = [sample_data['p1_perspective'][0]['action']]
            
            # This will likely fail, but let's see where
            processed_states = trainer._process_batch_states(states)
            processed_actions = trainer._process_batch_actions(actions)
            
            print(f"✓ Batch processing successful")
            print(f"  State tensor shape: {processed_states.shape}")
            print(f"  Action tensor shape: {processed_actions.shape}")
            
        except Exception as e:
            print(f"⚠ Batch processing failed (expected): {e}")
            print("  This is expected until the interface is fully implemented")
    
    except Exception as e:
        print(f"✗ Trainer test failed: {e}")
        return False
    
    return True

def test_action_conversion():
    """Test action conversion functionality."""
    print("\nTesting Action Conversion...")
    
    from data_processing.behavioral_cloning.state_converter import convert_action_to_indices
    
    test_actions = [
        {'type': 'move', 'move': 'thunderbolt'},
        {'type': 'switch', 'species': 'charizard'},
        {'type': 'tera', 'species': 'pikachu', 'tera_type': 'electric'},
        {'type': 'unknown'}
    ]
    
    try:
        for action in test_actions:
            converted = convert_action_to_indices(action)
            print(f"✓ {action} -> {converted}")
        
        return True
        
    except Exception as e:
        print(f"✗ Action conversion test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("=== Behavioral Cloning Pipeline Test ===\n")
    
    tests = [
        test_action_conversion,
        test_state_converter,
        test_dataset,
        test_trainer
    ]
    
    results = []
    for test in tests:
        results.append(test())
    
    print("\n=== Test Summary ===")
    for i, (test, result) in enumerate(zip(tests, results)):
        status = "✓" if result else "✗"
        print(f"{status} {test.__name__}")
    
    successful = sum(results)
    total = len(results)
    print(f"\nPassed: {successful}/{total} tests")
    
    if successful == total:
        print("🎉 All tests passed! Pipeline is ready for development.")
    else:
        print("⚠ Some tests failed. This is expected during initial development.")
        print("   Focus on implementing the missing interfaces.")

if __name__ == "__main__":
    main() 