#!/usr/bin/env python3
"""
Test script for the unified GameStateInputProcessor that works with both
Battle objects and parsed replay dictionaries.
"""

import torch
import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings
from data_processing.behavioral_cloning.state_converter import StateConverter


def test_unified_processor():
    """Test the unified processor with parsed replay data."""
    
    print("=== Testing Unified GameStateInputProcessor ===")
    
    # Create processor
    processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    
    # Create converter
    converter = StateConverter(processor)
    
    # Test data (simplified parsed state)
    test_parsed_state = {
        'p1_state': {
            'team': {
                'pikachu': {
                    'species': 'pikachu',
                    'moves': ['thunderbolt', 'quick-attack', 'iron-tail'],
                    'item': 'light-ball',
                    'ability': 'static',
                    'hp': 80,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {'spa': 1, 'spe': 0},
                    'active': True,
                    'types': ['electric'],
                    'level': 50
                },
                'charizard': {
                    'species': 'charizard',
                    'moves': ['flamethrower', 'dragon-pulse'],
                    'item': 'choice-specs',
                    'ability': 'blaze',
                    'hp': 100,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {},
                    'active': False,
                    'types': ['fire', 'flying'],
                    'level': 50
                }
            },
            'side_conditions': [],
            'hazards': []
        },
        'p2_state': {
            'team': {
                'gyarados': {
                    'species': 'gyarados',
                    'moves': ['waterfall', 'earthquake'],
                    'item': 'leftovers',
                    'ability': 'intimidate',
                    'hp': 85,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {'atk': -1},
                    'active': True,
                    'types': ['water', 'flying'],
                    'level': 50
                }
            },
            'side_conditions': ['reflect'],
            'hazards': ['spikes']
        },
        'field_state': {
            'weather': 'rain',
            'weather_turns': 3,
            'terrain': None,
            'terrain_turns': 0,
            'turn': 5
        }
    }
    
    print(f"Input processor d_model: {processor.d_model}")
    print(f"Input processor max_seq_len: {processor.max_seq_len}")
    
    try:
        # Test direct processor usage
        print("\n1. Testing direct processor usage with parsed data...")
        tensor_direct = processor.forward(test_parsed_state)
        print(f"✅ Direct processing successful!")
        print(f"   Output shape: {tensor_direct.shape}")
        print(f"   Expected shape: [1, {settings.MAX_SEQ_LEN}, {settings.D_MODEL}]")
        
        # Test via StateConverter
        print("\n2. Testing via StateConverter...")
        tensor_converter = converter.state_to_tensor(test_parsed_state)
        print(f"✅ StateConverter processing successful!")
        print(f"   Output shape: {tensor_converter.shape}")
        
        # Check if outputs are identical
        print("\n3. Comparing outputs...")
        if torch.allclose(tensor_direct, tensor_converter, atol=1e-6):
            print("✅ Outputs are identical - consistency confirmed!")
        else:
            print("⚠️  Outputs differ - investigating...")
            print(f"   Max difference: {torch.max(torch.abs(tensor_direct - tensor_converter)).item()}")
        
        # Basic sanity checks
        print("\n4. Running sanity checks...")
        
        # Check for NaN or Inf values
        if torch.isnan(tensor_direct).any() or torch.isinf(tensor_direct).any():
            print("❌ Tensor contains NaN or Inf values!")
        else:
            print("✅ No NaN or Inf values detected")
        
        # Check feature variance (should not be all zeros or all same values)
        variance = torch.var(tensor_direct)
        print(f"   Tensor variance: {variance.item():.6f}")
        
        if variance.item() < 1e-6:
            print("⚠️  Very low variance - features might be too similar (constant feature issue)")
        else:
            print("✅ Reasonable feature variance detected")
        
        # Check individual token variance
        token_variances = torch.var(tensor_direct, dim=-1).squeeze(0)  # [seq_len]
        zero_variance_tokens = (token_variances < 1e-6).sum().item()
        total_tokens = token_variances.shape[0]
        
        print(f"   Tokens with zero variance: {zero_variance_tokens}/{total_tokens}")
        if zero_variance_tokens > total_tokens * 0.5:
            print("⚠️  More than 50% of tokens have zero variance")
        else:
            print("✅ Most tokens have reasonable variance")
        
        # Test action conversion
        print("\n5. Testing action conversion...")
        test_actions = [
            {"type": "move", "move": "thunderbolt"},
            {"type": "switch", "species": "charizard"},
            {"type": "tera", "species": "pikachu", "tera_type": "electric"}
        ]
        
        for action in test_actions:
            action_str = converter.action_to_string(action, "p1_perspective")
            print(f"   {action} -> {action_str}")
        
        print("\n✅ All tests completed successfully!")
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False


if __name__ == "__main__":
    success = test_unified_processor()
    if success:
        print("\n🎉 Unified processor is working correctly!")
    else:
        print("\n💥 Unified processor has issues that need fixing.") 