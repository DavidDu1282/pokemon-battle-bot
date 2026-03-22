#!/usr/bin/env python3
"""Check database contents and start behavioral cloning training."""

import sys
import subprocess
from data_processing.replay_downloader.utils import get_mongo_collection

def main():
    print("=== MongoDB Database Check ===")
    
    # Check database connection and content
    try:
        collection = get_mongo_collection()
        if collection is None:
            print("❌ Could not connect to MongoDB")
            return
        
        total_replays = collection.count_documents({})
        print(f"✓ Connected to MongoDB successfully")
        print(f"✓ Total replays in database: {total_replays}")
        
        if total_replays == 0:
            print("⚠️  No replays found in database. You may need to run the replay downloader first.")
            print("   To download replays: python data_processing/replay_downloader/main.py --count 1000")
            return
        
        # Sample a few replays to check structure
        sample_replays = list(collection.find().limit(3))
        print(f"✓ Sample replay IDs: {[r.get('_id', 'no_id') for r in sample_replays]}")
        
        # Check if replays have log data
        logs_count = collection.count_documents({"log": {"$exists": True, "$ne": None}})
        print(f"✓ Replays with log data: {logs_count}/{total_replays}")
        
        if logs_count == 0:
            print("❌ No replays have log data. Cannot proceed with training.")
            return
            
    except Exception as e:
        print(f"❌ Database error: {e}")
        return
    
    print("\n=== Starting Behavioral Cloning Training ===")
    
    # Start training with all available replays
    cmd = [
        "python", "data_processing/behavioral_cloning/train_bc.py",
        "--extract-from-db",
        "--db-limit", str(total_replays),  # Use all replays
        "--epochs", "50",
        "--batch-size", "16",  # Smaller batch size for initial training
        "--lr", "1e-4",
        "--train-split", "0.8",
        "--save-dir", "checkpoints/bc_training"
    ]
    
    print(f"Running command: {' '.join(cmd)}")
    print("Training will save checkpoints every 10 epochs...")
    print("Press Ctrl+C to interrupt training if needed.\n")
    
    try:
        subprocess.run(cmd, check=True)
        print("\n✅ Training completed successfully!")
    except subprocess.CalledProcessError as e:
        print(f"\n❌ Training failed with exit code {e.returncode}")
    except KeyboardInterrupt:
        print("\n⏹️  Training interrupted by user")

if __name__ == "__main__":
    main() 