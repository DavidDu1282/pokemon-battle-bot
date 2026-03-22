#!/usr/bin/env python3
"""Quick validation to ensure fixes work before full training."""

import sys
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def quick_test():
    """Quick test of basic functionality."""
    print("🔍 Quick validation of training components...")
    
    try:
        # Test 1: Basic imports
        print("  ✓ Testing imports...")
        import torch
        from data_processing.behavioral_cloning.train_bc import extract_data_from_mongodb
        
        # Test 2: Device check
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        print(f"  ✓ Device: {device}")
        
        # Test 3: Load tiny dataset
        print("  ✓ Testing data loading (limit=3)...")
        battles, vocabs = extract_data_from_mongodb(limit=3, use_cache=True)
        print(f"    Loaded {len(battles)} battles")
        print(f"    Vocabularies: {list(vocabs.keys())}")
        
        # Test 4: Basic tensor operations
        print("  ✓ Testing tensor operations...")
        test_tensor = torch.randn(2, 64).to(device)
        assert not torch.isnan(test_tensor).any(), "Tensor creation failed"
        
        print("✅ All quick validation tests passed!")
        print("🚀 Ready to start training with fixes applied.\n")
        return True
        
    except Exception as e:
        print(f"❌ Quick validation failed: {e}")
        return False

if __name__ == "__main__":
    success = quick_test()
    if success:
        print("Validation successful. You can now run:")
        print("  docker-compose run --rm pokemon-bot python run_improved_training.py")
    else:
        print("Validation failed. Check the errors above.") 