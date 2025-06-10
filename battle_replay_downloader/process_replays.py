# process_replays.py
#
# Description:
# This script processes downloaded Pokémon Showdown replays stored in a MongoDB
# database. It parses the replay logs to reconstruct team data (Pokémon, moves,
# items, abilities) and updates the database records with this new information.
#
# Setup:
# 1. Make sure you have a MongoDB instance running with downloaded replay data.
# 2. Update the MONGO_CONNECTION_STRING to match your database connection.
# 3. Ensure log_parser.py is in the same directory.

import argparse
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure
from log_parser import reconstruct_teams_from_log

# --- Configuration ---

# === MongoDB Configuration ===
# Should match the settings in main.py
MONGO_CONNECTION_STRING = "mongodb://localhost:27017/"
MONGO_DB_NAME = "pokemon_showdown"
MONGO_COLLECTION_NAME = "replays"

def get_mongo_collection():
    """Establishes connection to MongoDB and returns the collection."""
    try:
        client = MongoClient(MONGO_CONNECTION_STRING, serverSelectionTimeoutMS=5000)
        client.admin.command('ismaster')
        print("✅ Successfully connected to MongoDB.")
        db = client[MONGO_DB_NAME]
        return db[MONGO_COLLECTION_NAME]
    except ConnectionFailure as e:
        print(f"❌ Could not connect to MongoDB: {e}")
        return None

def process_replays(collection, limit, process_all=False):
    """
    Fetches replays, reconstructs team data, and updates the documents.
    """
    if collection is None:
        return

    query = {} if process_all else {"reconstructed_teams": {"$exists": False}}
    
    replays_to_process = collection.find(query)
    if limit > 0:
        replays_to_process = replays_to_process.limit(limit)
    
    # Use count_documents for an accurate count respecting the query
    count = collection.count_documents(query)
    
    if process_all:
        print(f"Found {count} replays to process (including already processed).")
    else:
        print(f"Found {count} new replays to process.")
    
    if count == 0:
        print("No replays to process.")
        return

    processed_count = 0
    for replay in replays_to_process:
        replay_id = replay["_id"]
        
        try:
            log = replay.get("log")
            if not log:
                print(f"  - ⏭️  Skipping replay {replay_id} (no log data).")
                continue

            print(f"Processing replay: {replay_id}...")
            reconstructed_data = reconstruct_teams_from_log(log)
            
            collection.update_one(
                {"_id": replay_id},
                {"$set": {"reconstructed_teams": reconstructed_data}}
            )
            processed_count += 1
            print(f"  - ✅ Updated {replay_id} with reconstructed team data.")

        except Exception as e:
            print(f"  - ❌ An error occurred while processing {replay_id}: {e}")
    
    print(f"\n--- Processing finished. ---")
    print(f"Successfully processed and updated {processed_count} replays.")


def main():
    """Main function to run the script."""
    parser = argparse.ArgumentParser(
        description="Process Pokémon Showdown replay logs to reconstruct team data.",
        formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("--limit", type=int, default=0, 
                        help="Maximum number of replays to process. Use 0 for no limit.")
    parser.add_argument("--all", action="store_true",
                        help="Process all replays, including those already processed.")
    args = parser.parse_args()

    collection = get_mongo_collection()
    if collection:
        process_replays(collection, args.limit, args.all)

if __name__ == "__main__":
    main() 