#!/usr/bin/env python3
"""
Debug Script for Feature Extraction Pipeline
"""
import logging
import json
from pathlib import Path
import sys
import random

# Add project root to path to allow for absolute imports
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from data_processing.replay_downloader.utils import get_mongo_collection
from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from pokemon_ai.utils.features_extractor import extract_features_unified
from pokemon_ai.utils.damage_calculator import damage_calculator

# --- Logging Setup ---
logging.basicConfig(level=logging.DEBUG, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def main():
    """
    Fetches a single replay, parses it, extracts features for the first state,
    and logs the input and output for inspection.
    """
    try:
        logger.info("Connecting to MongoDB to fetch a replay...")
        collection = get_mongo_collection()
        if collection is None:
            logger.error("Failed to connect to MongoDB. Aborting.")
            return

        # Fetch one random replay that contains a log
        replay_doc = collection.find_one({"log": {"$exists": True, "$ne": None}})
        if not replay_doc:
            logger.error("No replay documents with logs found in the database.")
            return
        
        replay_id = replay_doc.get('_id', 'N/A')
        logger.info(f"Successfully fetched replay with ID: {replay_id}")

        # --- Step 1: Parse the replay to get state objects ---
        log = replay_doc['log']
        parsed_data = parse_replay_to_perspective_datasets(log)
        
        p1_data = parsed_data.get('p1_perspective', [])
        p2_data = parsed_data.get('p2_perspective', [])
        
        all_state_action_pairs = [(s, a, 'p1') for s, a in p1_data] + [(s, a, 'p2') for s, a in p2_data]

        if not all_state_action_pairs:
            logger.error(f"Could not parse any state-action pairs from replay {replay_id}.")
            return

        # --- Step 2: Get a sample state and convert to dictionary ---
        # Let's pick a random state from the middle of the battle for a more interesting example
        sample_index = len(all_state_action_pairs) // 2
        state_obj, action, perspective = all_state_action_pairs[sample_index]
        
        # This is the human-readable dictionary with names
        state_dict_before = state_obj.to_dict()

        logger.info(f"Selected a sample state from turn {state_dict_before.get('field_state', {}).get('turn', 'N/A')} for player '{perspective}'.")

        # --- Step 3: Instantiate dependencies and run feature extraction ---
        dmg_calc = damage_calculator()
        # This is the dictionary with names converted to numerical IDs and other features
        features_dict_after = extract_features_unified(state_dict_before, dmg_calc)

        # --- Step 4: Print the 'before' and 'after' dictionaries ---
        print("\n" + "="*40)
        print("      STATE DICTIONARY (BEFORE EXTRACTION)     ")
        print("="*40)
        print(json.dumps(state_dict_before, indent=2))

        print("\n" + "="*40)
        print("     FEATURE DICTIONARY (AFTER EXTRACTION)      ")
        print("="*40)
        print(json.dumps(features_dict_after, indent=2, sort_keys=True))

        logger.info("\nScript finished. The output above shows the input state with names and the output features with numerical IDs.")

    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)

if __name__ == "__main__":
    main() 