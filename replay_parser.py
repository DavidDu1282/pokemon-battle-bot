# replay_parser.py
#
# Description:
# This script processes Pokémon Showdown replays stored in a MongoDB database.
# It parses the battle log to extract (state, available_moves, chosen_move) tuples
# for the winning player. This data can be used for behavioral cloning.
# Note: This script uses a simplified approach because replay logs do not contain
# full information about teams (e.g., all 4 moves of a Pokémon if not all were used).
#
# Requirements:
# pip install pymongo

import asyncio
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
import pickle
import re

# --- Configuration ---

# === MongoDB Configuration ===
MONGO_CONNECTION_STRING = "mongodb://localhost:27017/"
MONGO_DB_NAME = "pokemon_showdown"
MONGO_COLLECTION_NAME = "replays"

# === Output Configuration ===
OUTPUT_FILE = "training_data.pkl"

# --- Main Script ---

def get_mongo_collection():
    """Establishes a connection to MongoDB."""
    try:
        client = MongoClient(MONGO_CONNECTION_STRING, serverSelectionTimeoutMS=5000)
        client.admin.command('ismaster')
        print("✅ Successfully connected to MongoDB.")
        db = client[MONGO_DB_NAME]
        return db[MONGO_COLLECTION_NAME]
    except ConnectionFailure as e:
        print(f"❌ Could not connect to MongoDB: {e}")
        return None

def parse_replay(log):
    """
    Parses a single replay log to extract training data.
    Returns a list of (state, available_moves, chosen_move) tuples.
    """
    training_samples = []
    
    lines = log.split('\n')
    
    # 1. Find the winner
    winner = None
    for line in lines:
        if line.startswith('|win|'):
            winner_name = line.split('|')[2]
            # Find which player (p1 or p2) the winner is
            for l in lines:
                if l.startswith('|player|') and winner_name in l:
                    winner = l.split('|')[2] # p1 or p2
                    break
            break
            
    if not winner:
        return [] # No winner found, skip this replay

    # 2. Infer movesets for the winner's pokemon
    movesets = {} # {pokemon_name: {move1, move2, ...}}
    poke_pattern = re.compile(r"\|poke\|" + re.escape(winner) + r"\|(.*?)\|.*")
    for line in lines:
        match = poke_pattern.match(line)
        if match:
            pokemon_name = match.group(1).split(',')[0]
            movesets[pokemon_name] = set()

    move_pattern = re.compile(r"\|move\|" + re.escape(winner) + r"a: (.*?)\|(?P<move>.*?)\|.*")
    for line in lines:
        match = move_pattern.match(line)
        if match:
            # The pokemon name in the move line might have a nickname
            # This is a simplification and might not always work.
            pokemon_name = match.group(1)
            move = match.group("move")
            
            # Find the base name from the initial poke list
            for base_name in movesets:
                if base_name in pokemon_name:
                    movesets[base_name].add(move)
                    break

    # 3. Step through the log and create state-action pairs
    active_pokemon = {'p1': None, 'p2': None}
    
    for i, line in enumerate(lines):
        if line.startswith('|turn|'):
            turn_number = int(line.split('|')[2])
            
            # Look ahead for the winner's move in this turn
            for next_line in lines[i+1:]:
                if next_line.startswith('|turn|'):
                    break # Reached the next turn
                
                move_match = re.compile(r"\|move\|" + re.escape(winner) + r"a: (.*?)\|(?P<move>.*?)\|.*").match(next_line)
                if move_match:
                    pokemon_name_from_move = move_match.group(1)
                    chosen_move = move_match.group("move")
                    
                    # Find base name
                    pokemon_base_name = None
                    for base_name in movesets:
                        if base_name in pokemon_name_from_move:
                            pokemon_base_name = base_name
                            break
                    
                    if pokemon_base_name and movesets.get(pokemon_base_name):
                        # Simplified state: just the active pokemon names
                        # A real implementation would track HP, status, etc.
                        state = {'active_p1': active_pokemon['p1'], 'active_p2': active_pokemon['p2']}
                        
                        available_moves = list(movesets[pokemon_base_name])
                        
                        if chosen_move in available_moves:
                             training_samples.append((state, available_moves, chosen_move))
                        
                    # We've processed this turn's move for the winner
                    break

        # Track active pokemon (simplified)
        switch_match = re.compile(r"\|switch\|(p[12])a: (.*?)\|.*").match(line)
        if switch_match:
            player = switch_match.group(1)
            pokemon_name = switch_match.group(2).split(',')[0]
            active_pokemon[player] = pokemon_name

    return training_samples


async def process_replays_from_db():
    """
    Fetches replays from DB, parses them, and saves training data.
    """
    collection = get_mongo_collection()
    if collection is None:
        return

    replays = list(collection.find())
    print(f"Found {len(replays)} replays to process.")

    all_training_data = []
    for i, replay in enumerate(replays):
        print(f"Processing replay {i+1}/{len(replays)}: {replay.get('id')}")
        log = replay.get("log")
        if log:
            samples = parse_replay(log)
            all_training_data.extend(samples)

    print(f"\nGenerated {len(all_training_data)} training samples.")

    # Save the processed data
    if all_training_data:
        with open(OUTPUT_FILE, 'wb') as f:
            pickle.dump(all_training_data, f)
        print(f"✅ Training data saved to {OUTPUT_FILE}")
    else:
        print("No training data was generated.")


def main():
    """Main function to run the script."""
    print("--- Replay Parser (Simplified) ---")
    asyncio.run(process_replays_from_db())
    print("\n--- Script finished. ---")


if __name__ == "__main__":
    main() 