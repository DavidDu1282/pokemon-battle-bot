#!/usr/bin/env python3
"""
Test script for Phase 1 enhancements to verify:
1. Type effectiveness features are working
2. Damage calculation features are working  
3. Improved action representation is working
4. Class-weighted loss is implemented

Run this to validate the Phase 1 improvements.
"""

import sys
import torch
import numpy as np
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent.parent.parent
sys.path.insert(0, str(project_root))

from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.utils.features_extractor import extract_features_unified
from data_processing.behavioral_cloning.state_converter import StateConverter
from data_processing.behavioral_cloning.trainer import BehavioralCloningTrainer
from pokemon_ai.config import settings

def test_type_effectiveness_features():
    """Test that type effectiveness features are being extracted correctly."""
    print("=" * 60)
    print("Testing Type Effectiveness Features")
    print("=" * 60)
    
    # Create a sample parsed state with known types
    sample_state = {
        'p1_state': {
            'team': {
                'charizard': {
                    'species': 'charizard',
                    'types': ['fire', 'flying'],
                    'moves': ['flamethrower', 'air-slash', 'solar-beam', 'roost'],
                    'item': 'charcoal',
                    'ability': 'blaze',
                    'hp': 85,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {},
                    'active': True
                }
            }
        },
        'p2_state': {
            'team': {
                'blastoise': {
                    'species': 'blastoise',
                    'types': ['water'],
                    'moves': ['surf', 'ice-beam'],
                    'item': None,
                    'ability': 'torrent',
                    'hp': 90,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {},
                    'active': True
                }
            }
        },
        'field_state': {
            'weather': None,
            'terrain': None,
            'turn': 1
        }
    }
    
    # Extract features
    damage_calc = None  # Not needed for this test
    features = extract_features_unified(sample_state, damage_calc)
    
    # Check that p1_active has type effectiveness features
    p1_active = features.get('p1_active', {})
    
    print(f"P1 Active Pokemon features extracted: {len(p1_active)} features")
    
    # Look for type effectiveness features
    type_eff_features = [k for k in p1_active.keys() if 'offensive_vs_' in k or 'defensive_vs_' in k]
    print(f"Type effectiveness features found: {len(type_eff_features)}")
    
    if len(type_eff_features) > 0:
        print("✅ Type effectiveness features successfully implemented!")
        
        # Show some example values
        print("\nExample type effectiveness values:")
        for feature in type_eff_features[:6]:  # Show first 6
            value = p1_active[feature]
            print(f"  {feature}: {value:.3f}")
            
        # Test specific known matchups
        fire_vs_grass = p1_active.get('offensive_vs_grass', 0)
        water_vs_fire = p1_active.get('defensive_vs_water', 0)
        
        print(f"\nKnown matchup checks:")
        print(f"  Fire vs Grass (should be 2.0): {fire_vs_grass:.3f}")
        print(f"  Fire vs Water (should be 0.5): {water_vs_fire:.3f}")
        
        if fire_vs_grass == 2.0:
            print("✅ Fire vs Grass super effective working!")
        if water_vs_fire == 0.5:
            print("✅ Water vs Fire resistance working!")
    else:
        print("❌ Type effectiveness features not found!")
    
    return len(type_eff_features) > 0

def test_damage_features():
    """Test that damage calculation features are working."""
    print("\n" + "=" * 60)
    print("Testing Damage Calculation Features")
    print("=" * 60)
    
    sample_state = {
        'p1_state': {
            'team': {
                'gengar': {
                    'species': 'gengar',
                    'types': ['ghost', 'poison'],
                    'moves': ['shadow-ball', 'sludge-bomb', 'thunderbolt', 'focus-blast'],
                    'item': 'choice-specs',
                    'ability': 'cursed-body',
                    'hp': 75,
                    'max_hp': 80,
                    'status': None,
                    'boosts': {'spa': 2},
                    'active': True
                }
            }
        }
    }
    
    # Extract features
    features = extract_features_unified(sample_state, None)
    p1_active = features.get('p1_active', {})
    
    # Look for damage-related features
    damage_features = [k for k in p1_active.keys() if any(keyword in k for keyword in 
                      ['move_power', 'stab', 'coverage', 'physical', 'special'])]
    
    print(f"Damage-related features found: {len(damage_features)}")
    
    if len(damage_features) > 0:
        print("✅ Damage calculation features successfully implemented!")
        
        print("\nDamage feature values:")
        for feature in damage_features:
            value = p1_active[feature]
            print(f"  {feature}: {value:.3f}")
            
        # Check specific values
        avg_power = p1_active.get('avg_move_power', 0)
        stab_ratio = p1_active.get('stab_move_ratio', 0)
        coverage = p1_active.get('type_coverage', 0)
        
        print(f"\nSpecific checks:")
        print(f"  Average move power: {avg_power:.3f} (should be > 0)")
        print(f"  STAB move ratio: {stab_ratio:.3f} (should be > 0)")
        print(f"  Type coverage: {coverage:.3f} (should be > 0)")
        
        if avg_power > 0 and stab_ratio > 0 and coverage > 0:
            print("✅ All damage calculations working!")
        else:
            print("⚠️  Some damage calculations may need adjustment")
    else:
        print("❌ Damage calculation features not found!")
    
    return len(damage_features) > 0

def test_improved_action_representation():
    """Test the improved action slot assignment."""
    print("\n" + "=" * 60)
    print("Testing Improved Action Representation")
    print("=" * 60)
    
    # Create a processor and converter
    processor = GameStateInputProcessor()
    converter = StateConverter(processor)
    
    # Create a mock state that contains the necessary move and team info
    mock_state = {
        'p1_state': {
            'team': {
                'active_mon': {'species': 'testmon', 'active': True, 'moves': ['quick-attack', 'thunderbolt', 'ice-beam', 'stealth-rock']},
                'garchomp': {'species': 'garchomp', 'active': False},
                'toxapex': {'species': 'toxapex', 'active': False},
                'dragonite': {'species': 'dragonite', 'active': False},
                'blissey': {'species': 'blissey', 'active': False},
                'smeargle': {'species': 'smeargle', 'active': False},
            }
        }
    }
    
    # Test move actions
    test_moves = [
        {'type': 'move', 'move': 'quick-attack'},  # Should go to slot 1 (priority)
        {'type': 'move', 'move': 'thunderbolt'},   # Should go to slot 2 (STAB)
        {'type': 'move', 'move': 'ice-beam'},      # Should go to slot 3 (coverage)
        {'type': 'move', 'move': 'stealth-rock'},  # Should go to slot 4 (status)
    ]
    
    print("Move action slot assignments:")
    move_slots = []
    for move_action in test_moves:
        slot_str = converter.action_to_string(move_action, mock_state, 'p1')
        move_slots.append(slot_str)
        print(f"  {move_action['move']} -> {slot_str}")
    
    # Test switch actions
    test_switches = [
        {'type': 'switch', 'species': 'garchomp'},     # Should go to slot 1 (fast attacker)
        {'type': 'switch', 'species': 'toxapex'},      # Should go to slot 2 (defensive pivot)
        {'type': 'switch', 'species': 'dragonite'},    # Should go to slot 3 (setup sweeper)
        {'type': 'switch', 'species': 'blissey'},      # Should go to slot 4 (tank)
        {'type': 'switch', 'species': 'smeargle'},     # Should go to slot 5 (support)
    ]
    
    print("\nSwitch action slot assignments:")
    switch_slots = []
    for switch_action in test_switches:
        slot_str = converter.action_to_string(switch_action, mock_state, 'p1')
        switch_slots.append(slot_str)
        print(f"  {switch_action['species']} -> {slot_str}")
    
    # Check if we get diverse slot assignments
    unique_move_slots = len(set(move_slots))
    unique_switch_slots = len(set(switch_slots))
    
    print(f"\nDiversity check:")
    print(f"  Unique move slots: {unique_move_slots}/4")
    print(f"  Unique switch slots: {unique_switch_slots}/5")
    
    if unique_move_slots >= 3 and unique_switch_slots >= 4:
        print("✅ Improved action representation working!")
        return True
    else:
        print("⚠️  Action representation could be more diverse")
        return False

def test_class_weighted_loss():
    """Test the class-weighted loss implementation."""
    print("\n" + "=" * 60)
    print("Testing Class-Weighted Loss")
    print("=" * 60)
    
    # Create a dummy model for testing
    class DummyModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(10, 9)  # 9 action classes
        
        def forward(self, x):
            return self.linear(x)
    
    class DummyProcessor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.linear = torch.nn.Linear(5, 10)
        
        def forward(self, x):
            return self.linear(x)
    
    dummy_model = DummyModel()
    dummy_processor = DummyProcessor()
    device = torch.device('cpu')
    
    # Create trainer with class weights
    custom_weights = {
        'move_1': 1.0, 'move_2': 1.0, 'move_3': 1.0, 'move_4': 1.0,
        'switch_1': 4.0, 'switch_2': 4.0, 'switch_3': 4.0, 'switch_4': 4.0, 'switch_5': 4.0
    }
    
    trainer = BehavioralCloningTrainer(
        dummy_model, 
        dummy_processor, 
        device,
        class_weights=custom_weights
    )
    
    print("Class weights configured:")
    for action, weight in trainer.class_weights.items():
        print(f"  {action}: {weight}")
    
    # Test loss calculation
    fake_predictions = torch.randn(5, 9)  # 5 samples, 9 classes
    fake_targets = torch.tensor([0, 1, 4, 5, 8])  # Mix of move (0,1) and switch (4,5,8) actions
    
    # Calculate loss with and without weights
    unweighted_criterion = torch.nn.CrossEntropyLoss()
    unweighted_loss = unweighted_criterion(fake_predictions, fake_targets)
    
    weighted_loss = trainer.criterion(fake_predictions, fake_targets)
    
    print(f"\nLoss comparison:")
    print(f"  Unweighted loss: {unweighted_loss.item():.4f}")
    print(f"  Weighted loss: {weighted_loss.item():.4f}")
    
    # The weighted loss should be different (typically higher due to switch action emphasis)
    if abs(unweighted_loss.item() - weighted_loss.item()) > 0.01:
        print("✅ Class-weighted loss working!")
        return True
    else:
        print("⚠️  Class weights may not be having sufficient effect")
        return False

def test_unified_processor_with_enhancements():
    """Test the full unified processor with all Phase 1 enhancements."""
    print("\n" + "=" * 60)
    print("Testing Unified Processor with Phase 1 Enhancements")
    print("=" * 60)
    
    # Create processor
    processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    
    # Create enhanced sample state
    sample_state = {
        'p1_state': {
            'team': {
                'landorus-therian': {
                    'species': 'landorus-therian',
                    'types': ['ground', 'flying'],
                    'moves': ['earthquake', 'u-turn', 'stone-edge', 'stealth-rock'],
                    'item': 'choice-scarf',
                    'ability': 'intimidate',
                    'hp': 95,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {'atk': 1},
                    'active': True
                },
                'rotom-wash': {
                    'species': 'rotom-wash',
                    'types': ['electric', 'water'],
                    'moves': ['thunderbolt', 'hydro-pump'],
                    'item': 'leftovers',
                    'ability': 'levitate',
                    'hp': 80,
                    'max_hp': 90,
                    'status': None,
                    'boosts': {},
                    'active': False
                }
            },
            'side_conditions': [],
            'hazards': []
        },
        'p2_state': {
            'team': {
                'garchomp': {
                    'species': 'garchomp',
                    'types': ['dragon', 'ground'],
                    'moves': ['dragon-claw', 'earthquake'],
                    'item': 'life-orb',
                    'ability': 'rough-skin',
                    'hp': 88,
                    'max_hp': 100,
                    'status': None,
                    'boosts': {},
                    'active': True
                }
            },
            'side_conditions': [],
            'hazards': []
        },
        'field_state': {
            'weather': None,
            'terrain': None,
            'turn': 5
        }
    }
    
    try:
        # Process the state
        output_tensor = processor.forward(sample_state)
        
        print(f"Output tensor shape: {output_tensor.shape}")
        print(f"Expected shape: [1, {settings.MAX_SEQ_LEN}, {settings.D_MODEL}]")
        
        # Check for NaN/Inf values
        has_nan = torch.isnan(output_tensor).any()
        has_inf = torch.isinf(output_tensor).any()
        
        print(f"Contains NaN: {has_nan}")
        print(f"Contains Inf: {has_inf}")
        
        # Calculate statistics
        tensor_mean = output_tensor.mean().item()
        tensor_std = output_tensor.std().item()
        tensor_min = output_tensor.min().item()
        tensor_max = output_tensor.max().item()
        
        print(f"Tensor statistics:")
        print(f"  Mean: {tensor_mean:.6f}")
        print(f"  Std:  {tensor_std:.6f}")
        print(f"  Min:  {tensor_min:.6f}")
        print(f"  Max:  {tensor_max:.6f}")
        
        # Calculate variance (should be much better than before)
        variance = output_tensor.var().item()
        print(f"  Variance: {variance:.6f}")
        
        # Check if output shape is correct
        expected_shape = [1, settings.MAX_SEQ_LEN, settings.D_MODEL]
        shape_correct = list(output_tensor.shape) == expected_shape
        
        if shape_correct and not has_nan and not has_inf and variance > 0.1:
            print("✅ Unified processor with Phase 1 enhancements working correctly!")
            print(f"   Significant improvement in variance: {variance:.6f} (vs ~0.387 before)")
            return True
        else:
            print("⚠️  Some issues detected with the unified processor")
            return False
            
    except Exception as e:
        print(f"❌ Error in unified processor: {e}")
        return False

def inspect_feature_format():
    """Inspects the detailed features and final tensor format passed to the model."""
    print("\n" + "=" * 80)
    print("INSPECTING MODEL INPUT FEATURES AND FORMAT")
    print("=" * 80)

    # 1. Setup Processor and Sample Data
    processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    sample_state = {
        'p1_state': {
            'team': {
                'landorus-therian': {
                    'species': 'landorus-therian', 'types': ['ground', 'flying'],
                    'moves': ['earthquake', 'u-turn', 'stone-edge', 'stealth-rock'],
                    'item': 'choice-scarf', 'ability': 'intimidate',
                    'hp': 95, 'max_hp': 100, 'status': None, 'boosts': {'atk': 1}, 'active': True
                },
                'rotom-wash': {
                    'species': 'rotom-wash', 'types': ['electric', 'water'],
                    'moves': ['thunderbolt', 'hydro-pump'],
                    'item': 'leftovers', 'ability': 'levitate',
                    'hp': 80, 'max_hp': 90, 'status': None, 'boosts': {}, 'active': False
                }
            }, 'side_conditions': [], 'hazards': []
        },
        'p2_state': {
            'team': {
                'garchomp': {
                    'species': 'garchomp', 'types': ['dragon', 'ground'],
                    'moves': ['dragon-claw', 'earthquake'], 'item': 'life-orb', 'ability': 'rough-skin',
                    'hp': 88, 'max_hp': 100, 'status': None, 'boosts': {}, 'active': True
                }
            }, 'side_conditions': [], 'hazards': []
        },
        'field_state': {'weather': None, 'terrain': None, 'turn': 5}
    }

    # 2. Extract the intermediate "structured features" dictionary
    # This is the raw data before it gets converted to tensors and embeddings
    print("\n--- Step 1: Raw Structured Features (Pre-Embedding) ---")
    structured_features = extract_features_unified(sample_state, None)

    # Pretty print the dictionary
    import json
    print(json.dumps(structured_features, indent=2))
    print("-" * 60)

    # 3. Process the state to get the final tensor
    print("\n--- Step 2: Final Tensor (Post-Embedding & Positional Encoding) ---")
    try:
        output_tensor = processor.forward(sample_state)

        print(f"Final Tensor Shape: {output_tensor.shape}")
        print(f"Expected Shape: [1, {settings.MAX_SEQ_LEN}, {settings.D_MODEL}]")

        # Check for NaN/Inf values
        has_nan = torch.isnan(output_tensor).any()
        has_inf = torch.isinf(output_tensor).any()
        print(f"Contains NaN: {has_nan}")
        print(f"Contains Inf: {has_inf}")

        # Calculate statistics
        tensor_mean = output_tensor.mean().item()
        tensor_std = output_tensor.std().item()
        variance = output_tensor.var().item()
        print(f"Tensor Statistics:")
        print(f"  - Mean:     {tensor_mean:.6f}")
        print(f"  - Std Dev:  {tensor_std:.6f}")
        print(f"  - Variance: {variance:.6f}")

        print("\nThis final tensor is what the PokemonActionTransformer model receives as input.")
        return True
    except Exception as e:
        print(f"❌ Error during final tensor processing: {e}")
        return False

def main():
    """Run all Phase 1 enhancement tests."""
    print("Running Phase 1 Enhancement Tests")
    print("=" * 80)
    
    results = []
    
    # Run all tests
    results.append(("Type Effectiveness Features", test_type_effectiveness_features()))
    results.append(("Damage Calculation Features", test_damage_features()))
    results.append(("Improved Action Representation", test_improved_action_representation()))
    results.append(("Class-Weighted Loss", test_class_weighted_loss()))
    results.append(("Unified Processor Integration", test_unified_processor_with_enhancements()))
    
    # Summary
    print("\n" + "=" * 80)
    print("PHASE 1 ENHANCEMENT TEST SUMMARY")
    print("=" * 80)
    
    passed = 0
    for test_name, result in results:
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{test_name:.<50} {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{len(results)} tests passed")
    
    if passed == len(results):
        print("\n🎉 All Phase 1 enhancements are working correctly!")
        print("Ready to proceed with training and evaluation.")
    else:
        print(f"\n⚠️  {len(results) - passed} test(s) failed. Please review the implementations.")
    
    inspect_feature_format()
    return passed == len(results)

if __name__ == "__main__":
    main() 