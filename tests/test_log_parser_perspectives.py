import sys
import json
from pathlib import Path
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure

# Add the parent directory to the system path to find the log_parser module
sys.path.insert(0, str(Path(__file__).parent.parent))
from battle_replay_downloader.log_parser import parse_replay_to_perspective_datasets
from battle_replay_downloader.utils import get_mongo_collection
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
    collection = get_mongo_collection()
    if collection is None:
        return

    # Process a few replays from the database
    for replay_doc in load_replays_from_db(collection, limit=3):
        replay_id = replay_doc.get('_id')
        log = replay_doc.get('log')

        if not log:
            print(f"\n--- Skipping Replay ID: {replay_id} (No 'log' field found) ---")
            continue

        print(f"\n\n{'='*15} Processing Replay ID: {replay_id} {'='*15}")
        datasets = parse_replay_to_perspective_datasets(log)

        # --- P1 Perspective ---
        print("\n=== P1 Perspective ===")
        if datasets['p1_perspective']:
            for i, (state, action) in enumerate(datasets['p1_perspective']):
                print(f"Turn {i+1}:")
                print("  State:", json.dumps(state.to_dict(), indent=2))
                print("  Action:", action)
                print()
        else:
            print("No decisions recorded for P1.")

        # --- P2 Perspective ---
        print("\n=== P2 Perspective ===")
        if datasets['p2_perspective']:
            for i, (state, action) in enumerate(datasets['p2_perspective']):
                print(f"Turn {i+1}:")
                print("  State:", json.dumps(state.to_dict(), indent=2))
                print("  Action:", action)
                print()
        else:
            print("No decisions recorded for P2.")
            
        # --- Observer Perspective ---
        print("\n=== Observer Perspective ===")
        if datasets['observer_perspective']:
            for i, (state, action) in enumerate(datasets['observer_perspective']):
                print(f"Turn {i+1}:")
                print("  State:", json.dumps(state.to_dict(), indent=2))
                print("  Action:", action)
                print()
        else:
            print("No data for observer perspective.")

if __name__ == "__main__":
    main()