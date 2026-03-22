#!/usr/bin/env python3
"""Test script to verify the training fixes work properly."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def test_data_extraction():
    """Test data extraction with our fixes."""
    print("=== Testing Data Extraction ===")
    
    try:
        from data_processing.behavioral_cloning.train_bc import extract_data_from_mongodb
        
        print("Loading small sample of battles...")
        battles, vocabs = extract_data_from_mongodb(limit=10, use_cache=True)
        
        print(f"✅ Loaded {len(battles)} battles")
        print(f"✅ Vocabularies: {list(vocabs.keys())}")
        
        for k, v in vocabs.items():
            print(f"  {k}: {len(v)} actions")
            
        return True
        
    except Exception as e:
        print(f"❌ Data extraction failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_training_components():
    """Test training components with our fixes."""
    print("\n=== Testing Training Components ===")
    
    try:
        import torch
        from data_processing.behavioral_cloning.train_bc import extract_data_from_mongodb, prepare_datasets
        from data_processing.behavioral_cloning.state_converter import StateConverter
        from data_processing.behavioral_cloning.trainer import BehavioralCloningTrainer
        from pokemon_ai.models.transformer import PokemonActionTransformer
        from pokemon_ai.processors.input_processor import GameStateInputProcessor
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {device}")
        
        # Load small dataset
        print("Loading data...")
        parsed_battles, vocabularies = extract_data_from_mongodb(limit=20, use_cache=True)
        
        # Create components
        print("Creating components...")
        temp_processor = GameStateInputProcessor(d_model=128, max_seq_len=16)
        state_converter = StateConverter(temp_processor)
        
        # Prepare datasets
        print("Preparing datasets...")
        train_loader, val_loader = prepare_datasets(parsed_battles, vocabularies, state_converter)
        
        print(f"✅ Train batches: {len(train_loader)}")
        print(f"✅ Val batches: {len(val_loader)}")
        
        # Test one batch
        print("Testing batch processing...")
        batch = next(iter(train_loader))
        print(f"✅ Batch keys: {list(batch.keys())}")
        print(f"✅ Batch size: {len(batch['state'])}")
        
        # Create model
        print("Creating model...")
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
        
        # Create trainer
        print("Creating trainer...")
        state_processor = GameStateInputProcessor(d_model=128, max_seq_len=16).to(device)
        trainer = BehavioralCloningTrainer(
            model=model,
            state_processor=state_processor,
            device=device,
            learning_rate=5e-5
        )
        
        print("✅ All components created successfully")
        return True
        
    except Exception as e:
        print(f"❌ Component test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_single_training_step():
    """Test a single training step to verify NaN fixes."""
    print("\n=== Testing Single Training Step ===")
    
    try:
        import torch
        from data_processing.behavioral_cloning.train_bc import extract_data_from_mongodb, prepare_datasets
        from data_processing.behavioral_cloning.state_converter import StateConverter
        from data_processing.behavioral_cloning.trainer import BehavioralCloningTrainer
        from pokemon_ai.models.transformer import PokemonActionTransformer
        from pokemon_ai.processors.input_processor import GameStateInputProcessor
        
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        # Quick setup
        parsed_battles, vocabularies = extract_data_from_mongodb(limit=50, use_cache=True)
        temp_processor = GameStateInputProcessor(d_model=64, max_seq_len=8)
        state_converter = StateConverter(temp_processor)
        train_loader, val_loader = prepare_datasets(parsed_battles, vocabularies, state_converter)
        
        max_vocab_size = max(len(vocab) for vocab in vocabularies.values())
        model = PokemonActionTransformer(
            d_model=64,
            nhead=4,
            num_encoder_layers=1,
            dim_feedforward=128,
            max_seq_len=8,
            num_base_actions=max_vocab_size,
            num_gimmick_choices=5,
            dropout=0.1
        ).to(device)
        
        state_processor = GameStateInputProcessor(d_model=64, max_seq_len=8).to(device)
        trainer = BehavioralCloningTrainer(
            model=model,
            state_processor=state_processor,
            device=device,
            learning_rate=1e-4
        )
        
        # Test one training epoch
        print("Running one training epoch...")
        train_metrics = trainer.train_epoch(train_loader)
        
        print(f"✅ Training completed!")
        print(f"  Loss: {train_metrics['loss']:.6f}")
        print(f"  Accuracy: {train_metrics['action_accuracy']:.6f}")
        print(f"  Samples: {train_metrics['samples']}")
        
        # Verify no NaN values
        if train_metrics['loss'] != train_metrics['loss']:  # NaN check
            print("❌ NaN loss detected!")
            return False
            
        print("✅ No NaN values detected in training metrics")
        return True
        
    except Exception as e:
        print(f"❌ Training step test failed: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    """Run all tests."""
    print("=== Testing Training Fixes ===\n")
    
    tests = [
        ("Data Extraction", test_data_extraction),
        ("Training Components", test_training_components),
        ("Single Training Step", test_single_training_step)
    ]
    
    results = {}
    for test_name, test_func in tests:
        print(f"\n{'='*50}")
        print(f"Running: {test_name}")
        print('='*50)
        
        try:
            result = test_func()
            results[test_name] = result
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results[test_name] = False
    
    # Summary
    print(f"\n{'='*50}")
    print("TEST SUMMARY")
    print('='*50)
    
    all_passed = True
    for test_name, result in results.items():
        status = "✅ PASS" if result else "❌ FAIL"
        print(f"{status} {test_name}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\n🎉 All tests passed! Training fixes are working correctly.")
        print("You can now run the full training with confidence.")
    else:
        print("\n⚠️  Some tests failed. Check the output above for details.")
    
    return all_passed

if __name__ == "__main__":
    main() 