#!/usr/bin/env python3
"""
Run Improved Behavioral Cloning Training with NaN Fixes

This script starts training with all the stability improvements and NaN handling.
"""

import os
import sys
import logging
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

def main():
    """Main training function with improvements."""
    print("=== Starting Improved Behavioral Cloning Training ===")
    print("🔧 Applied fixes:")
    print("  ✅ NaN detection and handling")
    print("  ✅ Gradient clipping")
    print("  ✅ Reduced learning rate and batch size")
    print("  ✅ State tensor validation")
    print("  ✅ Action bounds checking")
    print("  ✅ Robust error handling")
    print()
    
    # Import and run the main training
    try:
        from data_processing.behavioral_cloning.train_bc import main as train_main
        train_main()
    except Exception as e:
        print(f"\n❌ Training failed: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    print("\n🎉 Training completed successfully!")
    return True

if __name__ == "__main__":
    main() 