import sys
import json
from pathlib import Path
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# Add the parent directory to the system path to find the log_parser module
sys.path.insert(0, str(Path(__file__).parent.parent))
from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from data_processing.replay_downloader.utils import get_mongo_collection

# --- Configuration ---

# === MongoDB Configuration (from main.py) ===
def load_replays_from_db(collection, limit=3):
    """
    Fetches a specified number of replays from the MongoDB collection.

    Args:
        collection: The MongoDB collection object to query.
        limit (int): The maximum number of replays to fetch.

    Yields:
        A dictionary object for each replay found.
    """
    if collection is None:
        return

    print(f"\nAttempting to load up to {limit} replays from the database...")
    try:
        replays_cursor = collection.find().limit(limit)
        count = collection.count_documents({})
        if count == 0:
            print("No replays found in the database. Please run main.py to download some first.")
            return
            
        yield from replays_cursor

    except Exception as e:
        print(f"An error occurred while fetching replays: {e}")

# --- Main Execution ---

def main():
    """
    Connects to MongoDB, loads replay logs, and processes them to display
    the parsed state-action pairs from different perspectives.
    """
    print("Connecting to MongoDB...")
    collection = get_mongo_collection()
    if collection is None:
        print("❌ Failed to connect to MongoDB. Please ensure:")
        print("  1. Docker containers are running: docker-compose up -d")
        print("  2. MongoDB service is accessible")
        print("  3. Environment variables are set correctly")
        return

    print("✅ Connected to MongoDB successfully!")
    
    # Get total count
    try:
        total_count = collection.count_documents({})
        print(f"📊 Total replays in database: {total_count}")
        if total_count == 0:
            print("❌ No replays found in database. Please download some replays first.")
            return
    except Exception as e:
        print(f"❌ Error counting documents: {e}")
        return
    
    # Process replays from the database
    replay_docs = []
    for doc in load_replays_from_db(collection, limit=3):  # Test with 3 real replays
        replay_docs.append(doc)
    
    if not replay_docs:
        print("❌ No replay documents retrieved from database.")
        return
    
    print(f"📥 Retrieved {len(replay_docs)} replays for testing")
    
    # Process each replay
    for i, replay_doc in enumerate(replay_docs):
        replay_id = replay_doc.get('_id')
        log = replay_doc.get('log')
        if not log:
            print(f"\n--- Skipping Replay ID: {replay_id} (No 'log' field found) ---")
            continue
            
        print(f"\n\n{'='*15} Processing Replay {i+1}/{len(replay_docs)} - ID: {replay_id} {'='*15}")
        
        # Show log preview
        log_lines = log.split('\n')
        print(f"📝 Log has {len(log_lines)} lines")
        print(f"🔍 First few lines:")
        for j, line in enumerate(log_lines[:5]):
            if line.strip():
                print(f"  {j+1}: {line}")
        
        try:
            datasets = parse_replay_to_perspective_datasets(log)
            
            # --- P1 Perspective ---
            print(f"\n=== P1 Perspective ({len(datasets['p1_perspective'])} decisions) ===")
            if datasets['p1_perspective']:
                for j, (state, action) in enumerate(datasets['p1_perspective'][:50]):  # Show first 3
                    print(f"Decision {j+1}:")
                    
                    print("  State Summary:")
                    state_dict = state.to_dict()
                    print(f"    Turn: {state_dict['field_state']['turn']}")
                    
                    # P1 Info
                    p1_state = state_dict['p1_state']
                    p1_active_pokemon = p1_state.get('active_pokemon')
                    print(f"    P1 Active: {p1_active_pokemon.get('species', 'N/A') if p1_active_pokemon else 'N/A'}")
                    if p1_active_pokemon:
                        print(f"    P1 HP: {p1_active_pokemon.get('hp')}/{p1_active_pokemon.get('max_hp')}")
                        print(f"    P1 Moves: {p1_active_pokemon.get('moves', [])}")
                    
                    p1_bench_info = [
                        f"{p.get('species')}({p.get('hp', 0)}/{p.get('max_hp', 100)})"
                        for p in p1_state.get('bench', [])
                    ]
                    print(f"    P1 Bench: {p1_bench_info}")

                    # P2 Info
                    p2_state = state_dict['p2_state']
                    p2_active_pokemon = p2_state.get('active_pokemon')
                    print(f"    P2 Active: {p2_active_pokemon.get('species', 'N/A') if p2_active_pokemon else 'N/A'}")
                    if p2_active_pokemon:
                        print(f"    P2 HP: {p2_active_pokemon.get('hp')}/{p2_active_pokemon.get('max_hp')}")
                        print(f"    P2 Moves: {p2_active_pokemon.get('moves', [])}")

                    p2_bench_info = [
                        f"{p.get('species')}({p.get('hp', 0)}/{p.get('max_hp', 100)})"
                        for p in p2_state.get('bench', [])
                    ]
                    print(f"    P2 Bench: {p2_bench_info}")

                    print("  Action:", action)
                    print()
                if len(datasets['p1_perspective']) > 3:
                    print(f"  ... and {len(datasets['p1_perspective']) - 3} more decisions")
            else:
                print("No decisions recorded for P1.")

            # --- P2 Perspective ---
            print(f"\n=== P2 Perspective ({len(datasets['p2_perspective'])} decisions) ===")
            if datasets['p2_perspective']:
                for j, (state, action) in enumerate(datasets['p2_perspective'][:50]):  # Show first 3
                    print(f"Decision {j+1}:")
                    
                    print("  State Summary:")
                    state_dict = state.to_dict()
                    print(f"    Turn: {state_dict['field_state']['turn']}")
                    
                    # P1 Info
                    p1_state = state_dict['p1_state']
                    p1_active_pokemon = p1_state.get('active_pokemon')
                    print(f"    P1 Active: {p1_active_pokemon.get('species', 'N/A') if p1_active_pokemon else 'N/A'}")
                    if p1_active_pokemon:
                        print(f"    P1 HP: {p1_active_pokemon.get('hp')}/{p1_active_pokemon.get('max_hp')}")
                        print(f"    P1 Moves: {p1_active_pokemon.get('moves', [])}")
                    
                    p1_bench_info = [
                        f"{p.get('species')}({p.get('hp', 0)}/{p.get('max_hp', 100)})"
                        for p in p1_state.get('bench', [])
                    ]
                    print(f"    P1 Bench: {p1_bench_info}")

                    # P2 Info
                    p2_state = state_dict['p2_state']
                    p2_active_pokemon = p2_state.get('active_pokemon')
                    print(f"    P2 Active: {p2_active_pokemon.get('species', 'N/A') if p2_active_pokemon else 'N/A'}")
                    if p2_active_pokemon:
                        print(f"    P2 HP: {p2_active_pokemon.get('hp')}/{p2_active_pokemon.get('max_hp')}")
                        print(f"    P2 Moves: {p2_active_pokemon.get('moves', [])}")

                    p2_bench_info = [
                        f"{p.get('species')}({p.get('hp', 0)}/{p.get('max_hp', 100)})"
                        for p in p2_state.get('bench', [])
                    ]
                    print(f"    P2 Bench: {p2_bench_info}")

                    print("  Action:", action)
                    print()
                if len(datasets['p2_perspective']) > 3:
                    print(f"  ... and {len(datasets['p2_perspective']) - 3} more decisions")
            else:
                print("No decisions recorded for P2.")
                
            # --- Observer Perspective ---
            print(f"\n=== Observer Perspective ({len(datasets['observer_perspective'])} decisions) ===")
            if datasets['observer_perspective']:
                print(f"First 3 decisions captured for observer perspective")
                if len(datasets['observer_perspective']) > 3:
                    print(f"  ... and {len(datasets['observer_perspective']) - 3} more decisions")
            else:
                print("No data for observer perspective.")
                
        except Exception as e:
            print(f"❌ Error parsing replay {replay_id}: {e}")
            import traceback
            print(f"Traceback: {traceback.format_exc()}")
            continue

if __name__ == "__main__":
    main()