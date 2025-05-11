import json
import logging
import os
import requests

from pokemon_ai.config import SIDE_CONDITION_KEYS, FIELD_AND_WEATHER_KEYS, PRIMARY_STATUS_KEYS, GENDERS, POKEMON_EFFECT_FEATURE_KEYS, ALL_RAW_FIELDS_AND_WEATHERS
from collections import OrderedDict
from poke_env.data.normalize import to_id_str


# --- Configuration ---
POKEAPI_BASE_URL = "https://pokeapi.co/api/v2"
# Set a high limit to fetch all entries (adjust if needed based on API changes)
FETCH_LIMIT = 2000 # Increased limit as species count exceeds 1000
OUTPUT_DIR = "data"
OUTPUT_FILENAME = os.path.join(OUTPUT_DIR, "poke_mappings.json")

# Setup logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

# --- Manual Lists (Sorted Alphabetically for deterministic indexing) ---
# These are game concepts not directly represented by stable ID'd resources in PokeAPI V2

# Primary non-volatile statuses + confusion.
MANUAL_PRIMARY_STATUSES = PRIMARY_STATUS_KEYS

# Common Weather conditions
MANUAL_FIELDS_AND_WEATHERS = FIELD_AND_WEATHER_KEYS

# Common Volatile Statuses (This list can be *very* long, curated subset, needs careful review for specific needs)
# Note: "confusion" is often handled as a primary status, included here for completeness if needed.
MANUAL_EFFECTS = POKEMON_EFFECT_FEATURE_KEYS

# Common Side Conditions (applied to one side of the field)
MANUAL_SIDE_CONDITIONS = SIDE_CONDITION_KEYS

# Genders
MANUAL_GENDERS = GENDERS

# --- Helper Functions ---

def fetch_api_results(endpoint_name):
    """Fetches all results from a paginated PokéAPI endpoint."""
    logging.info(f"Fetching {endpoint_name}...")
    results = []
    # Some endpoints like 'pokemon-species' might require a different base or structure
    if endpoint_name == "pokemon-species":
        url = f"{POKEAPI_BASE_URL}/pokemon-species/"
    else:
        url = f"{POKEAPI_BASE_URL}/{endpoint_name}/"

    params = {"limit": FETCH_LIMIT, "offset": 0} # Attempt to get all in one go

    try:
        # Increased timeout significantly for potentially large requests
        response = requests.get(url, params=params, timeout=180)
        response.raise_for_status()
        data = response.json()
        count = data.get('count', 0)
        current_results = data.get('results', [])

        if not current_results and count > 0:
            logging.warning(f"Count for {endpoint_name} is {count}, but no results received in first fetch. Check API status or endpoint.")
            return []
        elif not current_results:
            logging.info(f"No results found for {endpoint_name}.")
            return []

        results.extend(current_results)
        logging.info(f"Fetched initial {len(results)}/{count} {endpoint_name}.")

        # Handle pagination if initial limit wasn't enough (though unlikely with FETCH_LIMIT=2000 for most)
        while data.get('next'):
            next_url = data.get('next')
            logging.info(f"Fetching next page for {endpoint_name}: {next_url}")
            response = requests.get(next_url, timeout=180)
            response.raise_for_status()
            data = response.json()
            next_results = data.get('results', [])
            results.extend(next_results)
            logging.info(f"Fetched total {len(results)}/{count} {endpoint_name}.")
            # Safety break in case of infinite loop issues (shouldn't happen with 'next': null)
            if not next_results:
                break

        if len(results) != count:
            logging.warning(f"Final count mismatch for {endpoint_name}: Got {len(results)}, expected {count}. Some data might be missing.")

        logging.info(f"Successfully fetched {len(results)} entries for {endpoint_name}.")
        return results

    except requests.exceptions.Timeout:
        logging.error(f"Timeout occurred while fetching {endpoint_name}.")
        return []
    except requests.exceptions.RequestException as e:
        logging.error(f"Error fetching {endpoint_name}: {e}")
        return []
    except json.JSONDecodeError:
        logging.error(f"Error decoding JSON for {endpoint_name}.")
        return []

def create_name_to_index_mapping_pokeapi(results, resource_name):
    """
    Creates Name -> Index and Index -> Name mappings from PokéAPI results.
    Sorts by PokéAPI ID to ensure stable index assignment. Includes 'none' at index 0.
    Indices generated are sequential (1, 2, 3...) specific to this resource type.
    """
    logging.info(f"Creating mappings for {resource_name}...")
    # No longer mapping PokeAPI ID <-> Index directly in the output structure
    name_to_idx = OrderedDict({"none": 0})
    idx_to_name = OrderedDict({0: "none"})

    extracted_data = []
    for item in results:
        name = item.get("name")
        url = item.get("url")
        if name and url:
            try:
                # Extract the PokéAPI ID from the URL for sorting
                pokeapi_id = int(url.strip('/').split('/')[-1])
                extracted_data.append({"id": pokeapi_id, "name": name})
            except (ValueError, IndexError):
                logging.warning(f"Could not parse ID from URL for {resource_name} '{name}': {url}")
        else:
            logging.warning(f"Missing name or URL in entry for {resource_name}: {item}")

    # Sort by PokéAPI ID for deterministic index assignment
    extracted_data.sort(key=lambda x: x["id"])

    processed_names = set(["none"]) # Keep track of names to handle duplicates
    processed_ids = set() # Keep track of PokéAPI IDs if needed for warnings

    for item in extracted_data:
        pokeapi_id = item["id"]
        name = to_id_str(item["name"])

        # Check for duplicate PokeAPI IDs if sorting didn't fully prevent issues
        # (e.g., if API returns multiple entries pointing to same ID inadvertently)
        if pokeapi_id in processed_ids:
            logging.warning(f"Duplicate PokéAPI ID {pokeapi_id} encountered for {resource_name} ('{name}'). Skipping subsequent entry.")
            continue

        # Check for duplicate names (more likely if API has aliases or inconsistencies)
        if name in processed_names:
            logging.warning(f"Duplicate name '{name}' found for {resource_name} with PokéAPI ID {pokeapi_id}. Skipping subsequent entry.")
            continue

        name_to_idx[name] = pokeapi_id
        idx_to_name[pokeapi_id] = name
        processed_names.add(name)
        processed_ids.add(pokeapi_id)

    total_size = len(idx_to_name) # Includes 'none' at index 0
    logging.info(f"Generated mappings for {resource_name}: Size = {total_size}")
    return {
        "NAME_TO_IDX": name_to_idx, # Name (slug) -> Sequential Index
        "IDX_TO_NAME": idx_to_name, # Sequential Index -> Name (slug)
        "SIZE": total_size
    }


def create_name_to_index_mapping_manual(manual_list, resource_name):
    """
    Creates Name -> Index and Index -> Name mappings for manual lists.
    Includes 'none' at index 0. Indices are sequential (1, 2, 3...)
    specific to this resource type. Assumes the input list provides
    the desired order.
    """
    logging.info(f"Creating mappings for manual list: {resource_name}...")
    # No longer creating pseudo ID <-> Index mappings
    name_to_idx = OrderedDict({"none": 0})
    idx_to_name = OrderedDict({0: "none"})

    next_idx = 1 # Start assigning sequential indices from 1
    processed_names = set(["none"]) # Keep track of names to handle duplicates

    for name in manual_list:
        processed_name = to_id_str(name) # Example normalization
        if not processed_name:
            logging.warning(f"Empty name encountered in manual list for {resource_name}. Skipping.")
            continue

        if processed_name in processed_names:
            logging.warning(f"Duplicate name '{processed_name}' found in manual list for {resource_name}. Skipping.")
            continue

        name_to_idx[processed_name] = next_idx
        idx_to_name[next_idx] = processed_name # Store the processed name
        processed_names.add(processed_name)
        next_idx += 1

    total_size = len(idx_to_name) # Includes 'none' at index 0
    logging.info(f"Generated mappings for {resource_name}: Size = {total_size}")
    return {
        "NAME_TO_IDX": name_to_idx, # Name (slug) -> Sequential Index
        "IDX_TO_NAME": idx_to_name, # Sequential Index -> Name (slug)
        "SIZE": total_size
    }

# --- Main Execution ---

if __name__ == "__main__":
    all_mappings = {}

    # Create output directory if it doesn't exist
    try:
        os.makedirs(OUTPUT_DIR, exist_ok=True)
        logging.info(f"Ensured output directory exists: {OUTPUT_DIR}")
    except OSError as e:
        logging.error(f"Failed to create output directory {OUTPUT_DIR}: {e}")
        # Depending on requirements, you might want to exit here
        pass # Continue and attempt saving later


    # --- PokéAPI Resources ---
    api_endpoints = {
        "POKEMON_FORMS": "pokemon", # Base species list
        "MOVES": "move",
        "ITEMS": "item",
        "ABILITIES": "ability",
        "TYPES": "type",
        # "STATUS": "move-ailment" # Decided against using this, relying on manual list below
    }

    for map_key, endpoint in api_endpoints.items():
        results = fetch_api_results(endpoint)
        if results:
            all_mappings[map_key] = create_name_to_index_mapping_pokeapi(results, map_key)
        else:
            logging.error(f"Failed to fetch or process data for {map_key}. Creating empty mapping.")
            # Provide default empty structure to avoid errors later if a key is expected
            all_mappings[map_key] = {
                # "ID_TO_IDX": OrderedDict({0: 0}),      # PokeAPI ID -> Sequential Index
                "NAME_TO_IDX": OrderedDict({"none": 0}), # Name (slug) -> Sequential Index
                "IDX_TO_NAME": OrderedDict({0: "none"}), # Sequential Index -> Name (slug)
                # "IDX_TO_ID": OrderedDict({0: 0}),      # Sequential Index -> PokeAPI ID
                "SIZE": 1                         # Size is 1 due to 'none'
            }
            # Add specific error handling or exit strategy if a critical mapping fails


    # --- Manual Lists ---
    manual_lists = {
        "STATUSES": MANUAL_PRIMARY_STATUSES,                  # Persistent statuses
        "EFFECTS": MANUAL_EFFECTS,       # Turn-based/temporary statuses
        "SIDE_CONDITIONS": MANUAL_SIDE_CONDITIONS,   # Field conditions affecting one side
        "FIELDS_AND_WEATHERS": ALL_RAW_FIELDS_AND_WEATHERS, # <-- Changed to use the new list
        "GENDERS": MANUAL_GENDERS
        # Add other manual categories here if needed
    }

    for map_key, manual_list_data in manual_lists.items():
        if manual_list_data: # Check if list is not empty
            all_mappings[map_key] = create_name_to_index_mapping_manual(manual_list_data, map_key)
        else:
            logging.warning(f"Manual list for {map_key} is empty. Creating empty mapping.")
            all_mappings[map_key] = {
                # "ID_TO_IDX": OrderedDict({0: 0}),      # Pseudo ID (Index) -> Sequential Index
                "NAME_TO_IDX": OrderedDict({"none": 0}), # Name (slug) -> Sequential Index
                "IDX_TO_NAME": OrderedDict({0: "none"}), # Sequential Index -> Name (slug)
                # "IDX_TO_ID": OrderedDict({0: 0}),      # Sequential Index -> Pseudo ID (Index)
                "SIZE": 1
            }

    # --- Save Mappings ---
    output_file_path = os.path.join(OUTPUT_DIR, "pkmn_mapping.json")
    logging.info(f"Attempting to save mappings to {output_file_path}...")

    try:
        # Convert OrderedDicts to regular dicts for JSON serialization if needed,
        # although json.dump handles them fine. Keeping them might be useful
        # if the order needs to be strictly preserved when loading back.
        # If strict dict is needed:
        # serializable_mappings = {
        #     key: {
        #         sub_key: dict(sub_value) if isinstance(sub_value, OrderedDict) else sub_value
        #         for sub_key, sub_value in value.items()
        #     }
        #     for key, value in all_mappings.items()
        # }

        with open(output_file_path, 'w', encoding='utf-8') as f:
            # Use ensure_ascii=False for proper UTF-8 encoding of names like Flabébé
            # Use indent=2 for readability
            json.dump(all_mappings, f, ensure_ascii=False, indent=2)
        logging.info(f"Successfully saved mappings to {output_file_path}")

    except IOError as e:
        logging.error(f"Failed to write mappings to {output_file_path}: {e}")
    except TypeError as e:
        logging.error(f"Data structure error during JSON serialization: {e}")
        # This might happen if non-serializable data slipped into the mappings
    except Exception as e:
        logging.error(f"An unexpected error occurred during saving: {e}")


    # --- Final Summary ---
    logging.info("--- Mapping Generation Summary ---")
    for map_key, mapping_data in all_mappings.items():
         size = mapping_data.get("SIZE", "N/A")
         logging.info(f"- {map_key}: {size} entries (including 'none')")
    logging.info("Mapping generation process completed.")
