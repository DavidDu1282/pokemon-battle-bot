#!/usr/bin/env python3
"""
Investigate the mismatch between training data distribution and evaluation performance.
"""

import sys
import pickle
import json
from pathlib import Path
from collections import defaultdict, Counter

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from data_processing.behavioral_cloning.state_converter import StateConverter
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings

def compare_training_vs_evaluation_data():
    """Compare the action distributions between training and evaluation data."""
    
    print("=== Comparing Training vs Evaluation Data ===")
    
    # Load training data
    cache_file = Path("data/bc_cache/parsed_battles.pkl")
    if not cache_file.exists():
        print("No cached training data found!")
        return
    
    with open(cache_file, 'rb') as f:
        training_battles = pickle.load(f)
    
    # Load evaluation results
    eval_file = Path("bc_evaluation_comprehensive.json")
    if not eval_file.exists():
        print("No evaluation results found!")
        return
    
    with open(eval_file, 'r') as f:
        eval_results = json.load(f)
    
    print(f"Training data: {len(training_battles)} examples")
    print(f"Evaluation data: {eval_results['evaluation_summary']['total_predictions']} predictions")
    
    # Initialize state converter
    temp_processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    state_converter = StateConverter(temp_processor)
    
    # Count training actions
    training_actions = defaultdict(int)
    for example in training_battles:
        if example['perspective'] == 'observer_perspective':
            continue
        try:
            action_str = state_converter.action_to_string(example['action'], example['perspective'])
            training_actions[action_str] += 1
        except:
            continue
    
    # Get evaluation performance
    eval_performance = eval_results['action_performance']
    
    print(f"\nAction Analysis:")
    print(f"{'Action':<12} {'Train %':<8} {'Eval Acc':<9} {'Eval Count':<10} {'Performance Gap'}")
    print("-" * 60)
    
    total_training = sum(training_actions.values())
    performance_gaps = []
    
    for action in sorted(training_actions.keys()):
        train_pct = training_actions[action] / total_training * 100
        
        if action in eval_performance:
            eval_acc = eval_performance[action]['accuracy'] * 100
            eval_count = eval_performance[action]['count']
            gap = eval_acc - (100/9)  # Gap from random baseline
            performance_gaps.append((action, train_pct, eval_acc, gap))
            
            print(f"{action:<12} {train_pct:>6.1f}% {eval_acc:>7.1f}% {eval_count:>8} {gap:>+7.1f}%")
        else:
            print(f"{action:<12} {train_pct:>6.1f}% {'N/A':<7} {'N/A':<8} {'N/A'}")
    
    # Analyze the correlation
    print(f"\n=== Correlation Analysis ===")
    
    # Sort by training frequency
    by_training_freq = sorted(performance_gaps, key=lambda x: x[1], reverse=True)
    print(f"\nMost frequent in training (should be easiest to learn):")
    for action, train_pct, eval_acc, gap in by_training_freq[:3]:
        print(f"  {action}: {train_pct:.1f}% training → {eval_acc:.1f}% accuracy ({gap:+.1f}% vs random)")
    
    # Sort by evaluation performance
    by_eval_performance = sorted(performance_gaps, key=lambda x: x[2], reverse=True)
    print(f"\nBest evaluation performance:")
    for action, train_pct, eval_acc, gap in by_eval_performance[:3]:
        print(f"  {action}: {train_pct:.1f}% training → {eval_acc:.1f}% accuracy ({gap:+.1f}% vs random)")
    
    print(f"\nWorst evaluation performance:")
    for action, train_pct, eval_acc, gap in by_eval_performance[-3:]:
        print(f"  {action}: {train_pct:.1f}% training → {eval_acc:.1f}% accuracy ({gap:+.1f}% vs random)")
    
    # Check for inverse correlation
    training_ranks = {action: i for i, (action, _, _, _) in enumerate(by_training_freq)}
    eval_ranks = {action: i for i, (action, _, _, _) in enumerate(by_eval_performance)}
    
    rank_correlations = []
    for action in training_ranks:
        if action in eval_ranks:
            rank_correlations.append((training_ranks[action], eval_ranks[action]))
    
    if rank_correlations:
        # Simple correlation check
        train_ranks = [x[0] for x in rank_correlations]
        eval_ranks = [x[1] for x in rank_correlations]
        
        # Spearman rank correlation (simplified)
        n = len(rank_correlations)
        d_squared_sum = sum((tr - er) ** 2 for tr, er in zip(train_ranks, eval_ranks))
        spearman_rho = 1 - (6 * d_squared_sum) / (n * (n**2 - 1))
        
        print(f"\nRank correlation between training frequency and eval performance: {spearman_rho:.3f}")
        if spearman_rho < -0.5:
            print("⚠️  STRONG NEGATIVE CORRELATION: Model performs worse on more frequent actions!")
        elif spearman_rho < 0:
            print("⚠️  Negative correlation: Model struggles with frequent actions")
        elif spearman_rho > 0.5:
            print("✅ Strong positive correlation: Model learns frequent actions better")
        else:
            print("~ Weak correlation")

def analyze_state_representation_quality():
    """Analyze if the state representation is meaningful."""
    
    print(f"\n=== State Representation Analysis ===")
    
    # Load a sample of training data
    cache_file = Path("data/bc_cache/parsed_battles.pkl")
    with open(cache_file, 'rb') as f:
        training_battles = pickle.load(f)
    
    # Initialize state converter
    temp_processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    )
    state_converter = StateConverter(temp_processor)
    
    # Sample states and check for patterns
    sample_size = 100
    state_tensors = []
    actions = []
    
    for i, example in enumerate(training_battles[:sample_size]):
        if example['perspective'] == 'observer_perspective':
            continue
        
        try:
            tensor = state_converter.state_to_tensor(example['state'])
            action_str = state_converter.action_to_string(example['action'], example['perspective'])
            
            state_tensors.append(tensor.numpy())
            actions.append(action_str)
            
        except Exception as e:
            continue
    
    if len(state_tensors) < 10:
        print("Not enough valid state tensors for analysis")
        return
    
    import numpy as np
    
    # Check for tensor quality issues
    state_array = np.array(state_tensors)
    
    print(f"State tensor analysis ({len(state_tensors)} samples):")
    print(f"  Shape: {state_array.shape}")
    print(f"  Mean: {np.mean(state_array):.4f}")
    print(f"  Std: {np.std(state_array):.4f}")
    print(f"  Min: {np.min(state_array):.4f}")
    print(f"  Max: {np.max(state_array):.4f}")
    
    # Check for constant values (bad sign)
    constant_features = np.sum(np.std(state_array, axis=0) < 1e-6)
    total_features = state_array.shape[1]
    
    print(f"  Constant features: {constant_features}/{total_features} ({constant_features/total_features*100:.1f}%)")
    
    if constant_features > total_features * 0.5:
        print("  ⚠️  Over 50% of features are constant - poor state representation!")
    elif constant_features > total_features * 0.2:
        print("  ⚠️  Over 20% of features are constant - suboptimal state representation")
    else:
        print("  ✅ Feature variation looks reasonable")
    
    # Check for NaN/inf values
    nan_count = np.sum(np.isnan(state_array))
    inf_count = np.sum(np.isinf(state_array))
    
    if nan_count > 0 or inf_count > 0:
        print(f"  ⚠️  Found {nan_count} NaN and {inf_count} inf values!")
    else:
        print("  ✅ No NaN/inf values found")
    
    # Check if different actions have different state patterns
    action_groups = defaultdict(list)
    for tensor, action in zip(state_tensors, actions):
        action_groups[action].append(tensor)
    
    print(f"\nAction-specific state analysis:")
    for action, tensors in action_groups.items():
        if len(tensors) >= 3:  # Need at least 3 samples
            action_array = np.array(tensors)
            action_mean = np.mean(action_array)
            action_std = np.std(action_array)
            print(f"  {action:<12}: {len(tensors):2} samples, mean={action_mean:.3f}, std={action_std:.3f}")
    
    # Check if states are too similar (indicating poor representation)
    if len(state_tensors) >= 10:
        # Calculate pairwise distances for a subset
        from scipy.spatial.distance import pdist
        distances = pdist(state_array[:20])  # Use first 20 for speed
        mean_distance = np.mean(distances)
        std_distance = np.std(distances)
        
        print(f"\nState diversity analysis:")
        print(f"  Mean pairwise distance: {mean_distance:.4f}")
        print(f"  Std pairwise distance: {std_distance:.4f}")
        
        if mean_distance < 0.1:
            print("  ⚠️  States are very similar - poor representation!")
        elif mean_distance < 1.0:
            print("  ⚠️  States may be too similar")
        else:
            print("  ✅ Good state diversity")

def recommend_fixes():
    """Provide specific recommendations based on the analysis."""
    
    print(f"\n=== Recommendations ===")
    
    print("Based on the analysis, here are the key issues and fixes:")
    
    print("\n1. **Inverse Performance-Frequency Correlation**")
    print("   Problem: Model performs worst on most common actions")
    print("   Fixes:")
    print("   - Implement class-weighted loss function")
    print("   - Use focal loss to focus on hard examples")
    print("   - Balance training data or use oversampling")
    print("   - Add regularization to prevent overfitting to rare actions")
    
    print("\n2. **State Representation Issues**")
    print("   Problem: State tensors may not capture strategic information")
    print("   Fixes:")
    print("   - Enhance state features (type effectiveness, move power, etc.)")
    print("   - Add battle context (turn number, momentum, etc.)")
    print("   - Include team composition features")
    print("   - Normalize state features properly")
    
    print("\n3. **Model Architecture**")
    print("   Problem: Current architecture may be too simple")
    print("   Fixes:")
    print("   - Add attention mechanisms")
    print("   - Use separate encoders for different state components")
    print("   - Implement hierarchical decision making (move vs switch)")
    print("   - Add recurrent components for battle flow")
    
    print("\n4. **Training Strategy**")
    print("   Problem: Standard cross-entropy loss may not be optimal")
    print("   Fixes:")
    print("   - Implement curriculum learning (easy → hard battles)")
    print("   - Use auxiliary losses for strategic understanding")
    print("   - Add data augmentation")
    print("   - Filter training data by rating/quality")

if __name__ == "__main__":
    compare_training_vs_evaluation_data()
    analyze_state_representation_quality()
    recommend_fixes() 