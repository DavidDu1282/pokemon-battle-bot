#!/usr/bin/env python3
"""
Debug NaN Loss Issues in Behavioral Cloning Training

This script identifies and fixes the source of NaN losses during training.
"""

import os
import sys
import torch
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from data_processing.behavioral_cloning.train_bc import extract_data_from_mongodb, create_action_vocabularies
from data_processing.behavioral_cloning.state_converter import StateConverter
from data_processing.behavioral_cloning.dataset import BehavioralCloningDataset, collate_behavioral_cloning_data
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings

def check_tensor_health(tensor: torch.Tensor, name: str) -> bool:
    """Check if tensor contains NaN, inf, or other problematic values."""
    if tensor is None:
        print(f"❌ {name}: tensor is None")
        return False
    
    has_nan = torch.isnan(tensor).any()
    has_inf = torch.isinf(tensor).any()
    min_val = tensor.min().item() if tensor.numel() > 0 else 0
    max_val = tensor.max().item() if tensor.numel() > 0 else 0
    
    status = "✅" if not (has_nan or has_inf) else "❌"
    print(f"{status} {name}: shape={tensor.shape}, has_nan={has_nan}, has_inf={has_inf}, min={min_val:.4f}, max={max_val:.4f}")
    
    return not (has_nan or has_inf)

def debug_state_conversion():
    """Debug state conversion process."""
    print("\n=== Debugging State Conversion ===")
    
    # Create minimal components
    temp_processor = GameStateInputProcessor(d_model=64, max_seq_len=32)
    state_converter = StateConverter(temp_processor)
    
    # Extract a small sample of data
    try:
        parsed_battles, vocabularies = extract_data_from_mongodb(limit=10, use_cache=True)
        print(f"Loaded {len(parsed_battles)} examples")
        
        if not parsed_battles:
            print("❌ No battles loaded - cannot debug")
            return False
        
        # Test state conversion on first few examples
        for i, example in enumerate(parsed_battles[:5]):
            print(f"\n--- Example {i+1} ---")
            try:
                state = example['state']
                if hasattr(state, 'to_dict'):
                    state = state.to_dict()
                
                # Convert state to tensor
                tensor = state_converter.state_to_tensor(state)
                is_healthy = check_tensor_health(tensor, f"State tensor {i+1}")
                
                if not is_healthy:
                    print(f"❌ Problematic state detected in example {i+1}")
                    print(f"  State keys: {list(state.keys()) if isinstance(state, dict) else 'Not a dict'}")
                    return False
                    
            except Exception as e:
                print(f"❌ Error converting state {i+1}: {e}")
                return False
        
        print("✅ State conversion appears healthy")
        return True
        
    except Exception as e:
        print(f"❌ Error in state conversion debug: {e}")
        return False

def debug_vocabulary_and_actions():
    """Debug action vocabulary and indices."""
    print("\n=== Debugging Action Vocabulary ===")
    
    try:
        parsed_battles, vocabularies = extract_data_from_mongodb(limit=100, use_cache=True)
        
        print(f"Vocabularies: {list(vocabularies.keys())}")
        for perspective, vocab in vocabularies.items():
            print(f"{perspective}: {len(vocab)} actions")
            
            # Check for problematic action indices
            action_indices = []
            for example in parsed_battles[:50]:
                if example.get('perspective') == perspective:
                    try:
                        temp_processor = GameStateInputProcessor(d_model=64, max_seq_len=32)
                        state_converter = StateConverter(temp_processor)
                        action_str = state_converter.action_to_string(example['action'], perspective)
                        action_idx = vocab.get(action_str, vocab.get('<UNK>', 0))
                        action_indices.append(action_idx)
                    except Exception as e:
                        print(f"❌ Error processing action: {e}")
                        action_indices.append(0)  # Default to 0
            
            if action_indices:
                min_idx = min(action_indices)
                max_idx = max(action_indices)
                print(f"  Action indices range: {min_idx} to {max_idx}")
                
                # Check if any indices are out of bounds
                if max_idx >= len(vocab):
                    print(f"❌ Out of bounds action index detected: {max_idx} >= {len(vocab)}")
                    return False
        
        print("✅ Action vocabularies appear healthy")
        return True
        
    except Exception as e:
        print(f"❌ Error in vocabulary debug: {e}")
        return False

def debug_model_forward():
    """Debug model forward pass."""
    print("\n=== Debugging Model Forward Pass ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    try:
        # Create model with safer parameters
        state_processor = GameStateInputProcessor(d_model=128, max_seq_len=16)
        
        # Get vocabulary size
        parsed_battles, vocabularies = extract_data_from_mongodb(limit=10, use_cache=True)
        max_vocab_size = max(len(vocab) for vocab in vocabularies.values()) if vocabularies else 100
        print(f"Max vocabulary size: {max_vocab_size}")
        
        model = PokemonActionTransformer(
            d_model=128,
            nhead=4,
            num_encoder_layers=2,
            dim_feedforward=256,
            max_seq_len=16,
            num_base_actions=max_vocab_size,
            num_gimmick_choices=10,
            dropout=0.1
        ).to(device)
        
        # Test with random input
        batch_size = 4
        seq_len = 8
        d_model = 128
        
        # Create random input
        test_input = torch.randn(batch_size, seq_len, d_model).to(device)
        
        print(f"Test input shape: {test_input.shape}")
        check_tensor_health(test_input, "Test input")
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(test_input)
        
        # Check outputs
        all_healthy = True
        for key, tensor in output.items():
            is_healthy = check_tensor_health(tensor, f"Model output '{key}'")
            all_healthy = all_healthy and is_healthy
        
        if not all_healthy:
            print("❌ Model produces unhealthy outputs")
            return False
        
        # Test loss computation
        target_actions = torch.randint(0, max_vocab_size, (batch_size,)).to(device)
        criterion = torch.nn.CrossEntropyLoss()
        
        try:
            loss = criterion(output['base_action'], target_actions)
            is_healthy = check_tensor_health(loss.unsqueeze(0), "Loss")
            if not is_healthy:
                print("❌ Loss computation produces NaN/inf")
                return False
        except Exception as e:
            print(f"❌ Error computing loss: {e}")
            return False
        
        print("✅ Model forward pass appears healthy")
        return True
        
    except Exception as e:
        print(f"❌ Error in model debug: {e}")
        import traceback
        traceback.print_exc()
        return False

def debug_full_pipeline():
    """Debug the full training pipeline with real data."""
    print("\n=== Debugging Full Pipeline ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    try:
        # Load data
        parsed_battles, vocabularies = extract_data_from_mongodb(limit=50, use_cache=True)
        
        # Filter examples
        p1_examples = [ex for ex in parsed_battles if ex['perspective'] == 'p1_perspective']
        p2_examples = [ex for ex in parsed_battles if ex['perspective'] == 'p2_perspective']
        all_examples = p1_examples + p2_examples
        
        if len(all_examples) < 10:
            print("❌ Not enough examples for testing")
            return False
        
        print(f"Testing with {len(all_examples)} examples")
        
        # Create components
        temp_processor = GameStateInputProcessor(d_model=128, max_seq_len=16)
        state_converter = StateConverter(temp_processor)
        
        # Create dataset
        dataset = BehavioralCloningDataset(
            examples=all_examples[:20],  # Use first 20 examples
            state_converter=state_converter,
            vocabularies=vocabularies
        )
        
        # Create dataloader
        from torch.utils.data import DataLoader
        dataloader = DataLoader(
            dataset, 
            batch_size=4, 
            shuffle=False, 
            collate_fn=collate_behavioral_cloning_data
        )
        
        # Test one batch
        batch = next(iter(dataloader))
        print(f"Batch keys: {list(batch.keys())}")
        print(f"Batch size: {len(batch['state'])}")
        
        # Create model
        max_vocab_size = max(len(vocab) for vocab in vocabularies.values())
        model = PokemonActionTransformer(
            d_model=128,
            nhead=4,
            num_encoder_layers=2,
            dim_feedforward=256,
            max_seq_len=16,
            num_base_actions=max_vocab_size,
            num_gimmick_choices=10,
            dropout=0.1
        ).to(device)
        
        # Process batch states
        states = batch['state']
        actions = batch['action_idx']
        
        print(f"Action indices: {actions}")
        print(f"Action indices range: {min(actions)} to {max(actions)}")
        
        # Check if action indices are valid
        if max(actions) >= max_vocab_size:
            print(f"❌ Action index {max(actions)} exceeds vocabulary size {max_vocab_size}")
            return False
        
        # Convert states
        state_converter = StateConverter(temp_processor)
        batch_tensors = []
        for i, state_dict in enumerate(states):
            try:
                tensor = state_converter.state_to_tensor(state_dict)
                is_healthy = check_tensor_health(tensor, f"State {i}")
                if not is_healthy:
                    return False
                batch_tensors.append(tensor)
            except Exception as e:
                print(f"❌ Error converting state {i}: {e}")
                return False
        
        # Stack and create sequences
        state_tensors = torch.stack(batch_tensors).to(device)
        
        # Create sequences (mimicking trainer behavior)
        seq_len = 8
        batch_size = state_tensors.shape[0]
        sequences = state_tensors.unsqueeze(1).expand(batch_size, seq_len, -1).clone()
        
        # Add positional encoding
        for i in range(seq_len):
            pos_encoding = torch.ones_like(sequences[:, i, :]) * (i * 0.01)
            sequences[:, i, :] += pos_encoding
        
        check_tensor_health(sequences, "Input sequences")
        
        # Forward pass
        model.eval()
        with torch.no_grad():
            output = model(sequences)
        
        # Check model output
        for key, tensor in output.items():
            if not check_tensor_health(tensor, f"Model output '{key}'"):
                return False
        
        # Test loss computation
        action_targets = torch.tensor(actions, dtype=torch.long).to(device)
        criterion = torch.nn.CrossEntropyLoss()
        
        try:
            loss = criterion(output['base_action'], action_targets)
            if not check_tensor_health(loss.unsqueeze(0), "Final loss"):
                print("❌ Loss computation failed")
                return False
            
            print(f"✅ Loss value: {loss.item():.6f}")
            
        except Exception as e:
            print(f"❌ Error in loss computation: {e}")
            return False
        
        print("✅ Full pipeline test passed")
        return True
        
    except Exception as e:
        print(f"❌ Error in full pipeline debug: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Main debugging function."""
    print("=== Behavioral Cloning NaN Loss Debugging ===")
    
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    
    # Test basic tensor operations
    test_tensor = torch.randn(4, 128)
    check_tensor_health(test_tensor, "Random tensor")
    
    # Test problematic operations that could cause NaN
    zero_tensor = torch.zeros(4, 128)
    result = torch.log(zero_tensor)  # This will create -inf
    check_tensor_health(result, "Log of zeros")
    
    # Test division by zero
    div_result = test_tensor / 0.0  # This will create inf
    check_tensor_health(div_result, "Division by zero")
    
    print("\nBasic tensor health checks completed.")

if __name__ == "__main__":
    main() 