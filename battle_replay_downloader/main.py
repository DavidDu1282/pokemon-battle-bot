# main.py
#
# Description:
# This script downloads Pokémon Showdown replays using its public API and
# stores them in a MongoDB database. It can be configured to search for
# replays by a specific user and/or format.
#
# Requirements:
# pip install requests pymongo
#
# Setup:
# 1. Make sure you have a MongoDB instance running (either locally or on a cloud service).
# 2. Update the MONGO_CONNECTION_STRING with your database connection details.
# 3. Configure the SEARCH_USER and SEARCH_FORMAT variables to define what replays to download.

import requests
import time
import argparse
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure, OperationFailure
from utils import get_mongo_collection
# --- Configuration ---

# === MongoDB Configuration ===
# Replace this with the connection string for your MongoDB instance.
# Example for a local instance: "mongodb://localhost:27017/"
MONGO_CONNECTION_STRING = "mongodb://localhost:27017/"
MONGO_DB_NAME = "pokemon_showdown"
MONGO_COLLECTION_NAME = "replays"

# === Pokémon Showdown API Configuration ===
# The base URLs for the replay search and individual replay data.
SEARCH_API_URL = "https://replay.pokemonshowdown.com/search.json"
REPLAY_BASE_URL = "https://replay.pokemonshowdown.com/"

# A list of Gen 9 singles formats to cycle through.
GEN9_SINGLES_FORMATS = [
    "gen9ou", "gen9ubers", "gen9uu", "gen9ru", "gen9nu", "gen9pu", "gen9zu",
    "gen9lc", "gen9monotype", "gen9randombattle", "gen9battlestadiumsingles"
]

# --- Main Script ---

# def get_mongo_collection():
#     """
#     Establishes a connection to MongoDB and returns the collection object.
#     Handles connection errors gracefully.
#     """
#     try:
#         client = MongoClient(MONGO_CONNECTION_STRING, serverSelectionTimeoutMS=5000)
#         # The ismaster command is cheap and does not require auth.
#         client.admin.command('ismaster')
#         print("✅ Successfully connected to MongoDB.")
#         db = client[MONGO_DB_NAME]
#         return db[MONGO_COLLECTION_NAME]
#     except ConnectionFailure as e:
#         print(f"❌ Could not connect to MongoDB: {e}")
#         print("Please ensure your MongoDB instance is running and the connection string is correct.")
#         return None

def download_replays(collection, search_user, search_formats, min_rating, max_replays):
    """
    Searches for and downloads replays, storing them in the provided MongoDB collection.
    Handles pagination by using the upload time of the last replay in a batch.
    """
    if collection is None:
        return

    print(f"🔍 Starting search for replays...")
    print(f"   - User: {search_user or 'Any'}")
    print(f"   - Formats: {', '.join(search_formats) or 'Any'}")
    print(f"   - Minimum Rating: {min_rating or 'Any'}")
    print(f"   - Target Replays: {max_replays if max_replays > 0 else 'Unlimited'}")

    replays_stored = 0
    pages_processed = 0
    last_upload_time = None
    format_index = 0
    consecutive_last_pages = 0

    while True:
        if 0 < max_replays <= replays_stored:
            print(f"\nReached target of {max_replays} stored replays. Halting.")
            break

        current_format = search_formats[format_index]

        # Construct the search query parameters
        params = {}
        if search_user:
            params['user'] = search_user
        
        params['format'] = current_format

        if last_upload_time:
            params['before'] = last_upload_time

        try:
            print(f"\n📄 Page {pages_processed + 1} | Format: {current_format} | Stored: {replays_stored}/{max_replays if max_replays > 0 else '∞'}")
            # Fetch a page of search results
            response = requests.get(SEARCH_API_URL, params=params)
            response.raise_for_status()  # Raise an exception for bad status codes (4xx or 5xx)
            search_results = response.json()
            
            if not search_results:
                print(f"   - No results found for format: {current_format}.")
                consecutive_last_pages += 1
                if consecutive_last_pages >= len(search_formats):
                    print("\nNo more results found across all formats. Download process complete.")
                    break
                
                format_index = (format_index + 1) % len(search_formats)
                continue

            # Process each replay from the search results (up to 50)
            for replay_info in search_results[:50]:
                replay_id = replay_info.get('id')
                if not replay_id:
                    continue
                
                # Use the replay ID as the unique _id in MongoDB to prevent duplicates
                if collection.find_one({"_id": replay_id}):
                    print(f"   - ⏭️  Skipping replay '{replay_id}' (already in database).")
                    continue

                # Download the full replay JSON data
                replay_data_url = f"{REPLAY_BASE_URL}{replay_id}.json"
                print(f"   - 📥 Downloading replay '{replay_id}'...")
                
                replay_response = requests.get(replay_data_url)
                if replay_response.status_code == 200:
                    replay_data = replay_response.json()

                    rating = replay_data.get('rating')
                    if min_rating and (rating is None or rating < min_rating):
                        print(f"   - ⏭️  Skipping replay '{replay_id}' (Rating: {rating or 'N/A'}, below threshold).")
                        continue
                    
                    # Set the MongoDB document's _id to the replay's unique ID
                    replay_data['_id'] = replay_id

                    # Insert the data into the collection
                    collection.insert_one(replay_data)
                    replays_stored += 1
                    print(f"   - ✅ Stored '{replay_id}'.")

                    if 0 < max_replays <= replays_stored:
                        break
                else:
                    print(f"   - ❌ Failed to download '{replay_id}' (Status: {replay_response.status_code}).")

                # Be respectful to the API and avoid sending requests too quickly
                time.sleep(0.5)

            pages_processed += 1
            
            # The API returns 51 results if there's another page.
            # We use the upload time of the 50th result (index 49) for pagination.
            if len(search_results) > 50:
                last_upload_time = search_results[49]['uploadtime']
                consecutive_last_pages = 0  # Reset counter since we found a full page
            else:
                # This is the last page for this format, don't update the time
                consecutive_last_pages += 1
                if consecutive_last_pages >= len(search_formats):
                    print("\nReached the last page of results for all formats. Download process complete.")
                    break

            format_index = (format_index + 1) % len(search_formats)

        except requests.exceptions.RequestException as e:
            print(f"❌ An error occurred during a network request: {e}")
            break
        except OperationFailure as e:
            print(f"❌ A database operation failed: {e}")
            break
        except Exception as e:
            print(f"❌ An unexpected error occurred: {e}")
            break


def main():
    """Main function to run the script."""
    parser = argparse.ArgumentParser(
        description="Download Pokémon Showdown replays.",
        formatter_class=argparse.RawTextHelpFormatter,
        epilog="""
Examples:
  # Download recent 'gen9ou' replays from any user with a rating of at least 1500
  python main.py --format gen9ou --rating 1500

  # Download 500 replays from user 'zarel'
  python main.py --user zarel --count 500

  # Download replays continuously for 'gen9randombattle'
  python main.py --format gen9randombattle --count -1
  
  # Download 50000 replays from all Gen 9 singles formats with a rating of 1300+
  python main.py --count 50000 --rating 1300
""")
    parser.add_argument("--user", help="Username to search for replays.")
    parser.add_argument("--format", nargs='+', default=GEN9_SINGLES_FORMATS,
                        help="Format(s) to search for replays (e.g., gen9ou gen9uu). Defaults to all Gen 9 singles formats.")
    parser.add_argument("--rating", type=int, default=None, help="Minimum rating of replays to download.")
    parser.add_argument("--count", type=int, default=100, help="Target number of replays to download. Use -1 for no limit.")
    args = parser.parse_args()

    print("--- Pokémon Showdown Replay Downloader ---")
    collection = get_mongo_collection()
    if collection is not None:
        download_replays(collection, args.user, args.format, args.rating, args.count)
    print("\n--- Script finished. ---")


if __name__ == "__main__":
    main()
