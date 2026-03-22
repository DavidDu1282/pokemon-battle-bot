#!/usr/bin/env python3
"""
Debug script to check if the training data was affected by the state conversion bug.
"""

import sys
import pickle
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from data_processing.behavioral_cloning.state_converter import StateConverter
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings

def test_training_data_conversion():
    """Test if the cached training data has the same state conversion issues."""
    
    print("=== Testing Training Data State Conversion ===")
    
    # Load cached training data
    cache_file = Path("data/bc_cache/parsed_battles.pkl")
    if not cache_file.exists():
        print("No cached training data found!")
        return
    
    print("Loading cached training data...")
    with open(cache_file, 'rb') as f:
        parsed_battles = pickle.load(f)
    
    print(f"Loaded {len(parsed_battles)} training examples")
    
    # Initialize state converter (same as used in training)
    temp_processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    state_converter = StateConverter(temp_processor)
    
    # Test state conversion on a sample of training data
    conversion_errors = 0
    successful_conversions = 0
    sample_size = min(100, len(parsed_battles))
    
    print(f"Testing state conversion on {sample_size} examples...")
    
    for i, example in enumerate(parsed_battles[:sample_size]):
        try:
            state = example['state']
            perspective = example['perspective']
            
            # Skip observer perspective
            if perspective == 'observer_perspective':
                continue
            
            # Test state conversion (this is what happens during training)
            tensor = state_converter.state_to_tensor(state)
            
            # Test action conversion
            action_str = state_converter.action_to_string(example['action'], perspective)
            
            successful_conversions += 1
            
            if i < 5:  # Show details for first few examples
                print(f"  Example {i+1}: State type: {type(state)}, Action: {action_str}")
                
        except Exception as e:
            conversion_errors += 1
            if conversion_errors <= 5:  # Show first few errors
                print(f"  ERROR in example {i+1}: {e}")
                print(f"    State type: {type(example['state'])}")
                print(f"    Perspective: {example.get('perspective', 'unknown')}")
    
    print(f"\nResults:")
    print(f"  Successful conversions: {successful_conversions}")
    print(f"  Conversion errors: {conversion_errors}")
    print(f"  Error rate: {conversion_errors / sample_size * 100:.1f}%")
    
    if conversion_errors > 0:
        print(f"\n⚠️  WARNING: Training data had {conversion_errors} conversion errors!")
        print("This means the model was trained on corrupted/dummy data for these examples.")
        print("The model needs to be retrained with the fixed state converter.")
    else:
        print(f"\n✅ Training data conversion looks good!")
    
    # Test the specific bug we found
    print(f"\n=== Testing Specific Bug ===")
    
    # Find a FullParsedState example
    full_parsed_state_example = None
    for example in parsed_battles[:100]:
        if hasattr(example['state'], 'to_dict'):
            full_parsed_state_example = example
            break
    
    if full_parsed_state_example:
        print("Found FullParsedState example, testing conversion...")
        state = full_parsed_state_example['state']
        
        # Test old (buggy) conversion approach
        try:
            # This would fail with the old code
            p1_state = state.get('p1_state', {})  # This line would fail
            print("❌ Old approach would have failed here!")
        except AttributeError as e:
            print(f"✅ Confirmed: Old approach fails with: {e}")
        
        # Test new (fixed) conversion approach
        try:
            if hasattr(state, 'to_dict'):
                state_dict = state.to_dict()
                p1_state = state_dict.get('p1_state', {})
                print("✅ New approach works correctly!")
            else:
                print("State is already a dict")
        except Exception as e:
            print(f"❌ New approach failed: {e}")
    else:
        print("No FullParsedState examples found in sample")

def analyze_action_distribution():
    """Analyze the action distribution in training data to understand low accuracy."""
    
    print("\n=== Analyzing Action Distribution ===")
    
    cache_file = Path("data/bc_cache/parsed_battles.pkl")
    if not cache_file.exists():
        print("No cached training data found!")
        return
    
    with open(cache_file, 'rb') as f:
        parsed_battles = pickle.load(f)
    
    # Initialize state converter
    temp_processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    state_converter = StateConverter(temp_processor)
    
    # Count actions by perspective
    action_counts = {
        'p1_perspective': {},
        'p2_perspective': {}
    }
    
    conversion_errors = 0
    total_processed = 0
    
    for example in parsed_battles:
        perspective = example['perspective']
        
        # Skip observer perspective
        if perspective == 'observer_perspective':
            continue
        
        if perspective not in action_counts:
            continue
        
        try:
            action_str = state_converter.action_to_string(example['action'], perspective)
            action_counts[perspective][action_str] = action_counts[perspective].get(action_str, 0) + 1
            total_processed += 1
        except Exception as e:
            conversion_errors += 1
            if conversion_errors <= 3:
                print(f"Action conversion error: {e}")
    
    print(f"Processed {total_processed} examples with {conversion_errors} errors")
    
    # Show action distributions
    for perspective in ['p1_perspective', 'p2_perspective']:
        print(f"\n{perspective} action distribution:")
        counts = action_counts[perspective]
        total = sum(counts.values())
        
        if total == 0:
            print("  No valid actions found!")
            continue
        
        # Sort by frequency
        sorted_actions = sorted(counts.items(), key=lambda x: x[1], reverse=True)
        
        for action, count in sorted_actions:
            percentage = count / total * 100
            print(f"  {action:12}: {count:6} ({percentage:5.1f}%)")
    
    # Calculate class imbalance
    all_counts = {}
    for perspective_counts in action_counts.values():
        for action, count in perspective_counts.items():
            all_counts[action] = all_counts.get(action, 0) + count
    
    if all_counts:
        total_actions = sum(all_counts.values())
        max_count = max(all_counts.values())
        min_count = min(all_counts.values())
        imbalance_ratio = max_count / min_count if min_count > 0 else float('inf')
        
        print(f"\nClass imbalance analysis:")
        print(f"  Total actions: {total_actions}")
        print(f"  Most frequent action: {max_count} examples")
        print(f"  Least frequent action: {min_count} examples")
        print(f"  Imbalance ratio: {imbalance_ratio:.1f}:1")
        
        if imbalance_ratio > 10:
            print("  ⚠️  Severe class imbalance detected! This explains low accuracy.")

if __name__ == "__main__":
    test_training_data_conversion()
    analyze_action_distribution() 