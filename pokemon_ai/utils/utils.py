# pokemon_ai/utils.py
import json
import logging 
import os
import torch

from typing import Optional, Dict # Ensure Optional is imported for type hints
from poke_env.data import GenData
from poke_env.data.normalize import to_id_str
from poke_env.battle import PokemonType, Status, Weather, Field, SideCondition, Effect, PokemonGender # For type hinting and enum conversion

# --- Setup Logging ---
logger = logging.getLogger(__name__)

# --- GenData Caching ---
_GEN_DATA_CACHE: Dict[int, GenData] = {gen: GenData.from_gen(gen) for gen in range(1, 10)}

def get_gen_data(gen: int = 9) -> GenData:
    """Returns cached GenData for a specific generation."""
    return _GEN_DATA_CACHE.get(gen, _GEN_DATA_CACHE.get(9)) # Default to Gen 9 if invalid

# --- Configuration & Data Loading ---

# Determine the path to the mapping file relative to this config file.
# Adjust if your structure is different (e.g., '../data/pkmn_mapping.json')
_UTILS_DIR = os.path.dirname(__file__)
MAPPING_FILE_PATH = os.path.join(_UTILS_DIR, '../../data/pkmn_mapping.json') # Make path accessible if needed elsewhere
if not os.path.isabs(MAPPING_FILE_PATH):
    # Resolve relative path based on the location of config.py
    MAPPING_FILE_PATH = os.path.abspath(MAPPING_FILE_PATH)


# Load the mapping data
try:
    logger.info(f"Loading Pokémon mapping data from: {MAPPING_FILE_PATH}")
    with open(MAPPING_FILE_PATH, 'r', encoding='utf-8') as f:
        _POKEMON_DATA_MAPS = json.load(f)
    logger.info("Successfully loaded Pokémon mapping data.")
except FileNotFoundError:
    logger.error(f"FATAL: Mapping file not found at {MAPPING_FILE_PATH}")
    logger.error("Please ensure 'pkmn_mapping.json' exists in the correct location relative to utils.py.")
    raise FileNotFoundError(f"pkmn_mapping.json not found at {MAPPING_FILE_PATH}")
except json.JSONDecodeError as e:
    logger.error(f"FATAL: Could not decode JSON from {MAPPING_FILE_PATH}. Error: {e}")
    raise ValueError(f"Invalid JSON file: {MAPPING_FILE_PATH}")

# --- Helper Function to Safely Get Map Size ---
def _get_map_size(key, data_map=_POKEMON_DATA_MAPS, include_padding_slot=True):
    """
    Gets the size (length) of a list or dict from the loaded mapping data.
    """
    if key == 'POKEMON_FORMS':
        # The vocabulary size must accommodate the largest ID from either our custom
        # mapping or the official Pokedex numbers.
        
        # 1. Get max ID from our custom map
        custom_map = data_map.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {})
        max_custom_id = 0
        if custom_map:
            # We can't just use len(), as IDs might not be contiguous.
            # We need to find the highest value in the dictionary.
            max_custom_id = max(custom_map.values())

        # 2. Get max ID from poke-env's Pokedex
        pokedex = get_gen_data(9).pokedex
        max_dex_num = 0
        if pokedex:
            for mon_data in pokedex.values():
                if 'num' in mon_data and mon_data['num'] > 0:
                     max_dex_num = max(max_dex_num, mon_data['num'])
        
        # The vocab size must be 1 greater than the highest possible ID.
        return max(max_custom_id, max_dex_num) + 1

    if key not in data_map:
        logger.error(f"Configuration Error: Key '{key}' not found in {MAPPING_FILE_PATH}")
        raise KeyError(f"Key '{key}' not found in pkmn_mapping.json")

    data = data_map[key]

    if isinstance(data, (list, dict)):
        size = int(max(data['IDX_TO_NAME'], key=int)) + 1
        if include_padding_slot:
            final_size = size
        else: 
            final_size = size + 1
        final_size = size

        if final_size <= 1:
            logger.warning(f"Map for key '{key}' has size {final_size}. Is this expected?")

        return final_size
    else:
        logger.error(f"Configuration Error: Data for key '{key}' in {MAPPING_FILE_PATH} is not a list or dict (found type: {type(data)}).")
        raise TypeError(f"Data for key '{key}' in pkmn_mapping.json is not a list or dict.")

# --- Define Vocabulary Size Constants ---
# Call _get_map_size for each required vocabulary.
# Adjust the `include_padding_slot` argument if your mapping structure differs
# from the assumption made in the _get_map_size docstring/logic.
# (Assuming map INCLUDES padding slot -> use include_padding_slot=True, which means final_size = len(map))
try:
    # --- Core Vocabularies ---
    # If your map has ["<PAD>", "species1", ...] -> use True (or omit, as it's default)
    NUM_POKEMON_FORMS         = _get_map_size('POKEMON_FORMS', include_padding_slot=True)
    NUM_ABILITIES       = _get_map_size('ABILITIES', include_padding_slot=True)
    NUM_MOVES           = _get_map_size('MOVES', include_padding_slot=True)
    NUM_ITEMS           = _get_map_size('ITEMS', include_padding_slot=True)
    NUM_TYPES           = _get_map_size('TYPES', include_padding_slot=True) # Assumes '<PAD>' or 'None' type exists
    NUM_STATUSES        = _get_map_size('STATUSES', include_padding_slot=True) # e.g., ["<PAD>", "slp", "brn", ...]
    NUM_EFFECTS       = _get_map_size('EFFECTS', include_padding_slot=True) # e.g., ["<PAD>", "confusion", ...]
# {
#   "POKEMON_FORMS",
#   "MOVES",
#   "ITEMS",
#   "ABILITIES",
#   "TYPES",
#   "STATUSES",
#   "EFFECTS",
#   "SIDE_CONDITIONS",
#   "WEATHERS", 
#   "GENDERS"
# }
    # --- Field Conditions ---
    NUM_SIDE_CONDITIONS = _get_map_size('SIDE_CONDITIONS', include_padding_slot=True) # e.g., ["<PAD>", "spikes", "toxicspikes", ...]
    NUM_FIELDS_AND_WEATHERS = _get_map_size('FIELDS_AND_WEATHERS', include_padding_slot=True) # e.g., ["<PAD>", "RainDance", "SunnyDay", ...]
    # NUM_TERRAINS        = _get_map_size('terrains', include_padding_slot=True) # e.g., ["<PAD>", "ElectricTerrain", ...]

    # --- Other Mappings (Add as needed) ---
    NUM_GENDERS         = _get_map_size('GENDERS', include_padding_slot=True) # e.g., ["<PAD>", "M", "F", "N"]
    # ... add any other counts derived from your mapping file

    logger.info("Vocabulary sizes defined:")
    logger.info(f"  NUM_POKEMON_FORMS: {NUM_POKEMON_FORMS}")
    logger.info(f"  NUM_MOVES: {NUM_MOVES}")
    logger.info(f"  NUM_ABILITIES: {NUM_ABILITIES}")
    logger.info(f"  NUM_ITEMS: {NUM_ITEMS}")
    logger.info(f"  NUM_TYPES: {NUM_TYPES}")
    logger.info(f"  NUM_STATUS: {NUM_STATUSES}")
    # Add logging for other constants if desired

except (KeyError, TypeError) as e:
    logger.error(f"FATAL: Failed to define vocabulary sizes from mapping file. Error: {e}")
    # Re-raise the exception to halt execution if config is invalid
    raise

# --- Constants for default/unknown IDs ---
# These are derived from _POKEMON_DATA_MAPS, assuming 'none' or a similar key maps to 0 or a default.
# If 'none' isn't explicitly in your maps for a category, it will default to 0.
_DEFAULT_UNKNOWN_ID = 0 

_POKEMON_FORMS_MAP = _POKEMON_DATA_MAPS.get('POKEMON_FORMS', {}).get('NAME_TO_IDX', {})
_ITEMS_MAP = _POKEMON_DATA_MAPS.get('ITEMS', {}).get('NAME_TO_IDX', {})
_ABILITIES_MAP = _POKEMON_DATA_MAPS.get('ABILITIES', {}).get('NAME_TO_IDX', {})
_TYPES_MAP = _POKEMON_DATA_MAPS.get('TYPES', {}).get('NAME_TO_IDX', {})
_STATUSES_MAP = _POKEMON_DATA_MAPS.get('STATUSES', {}).get('NAME_TO_IDX', {})
_GENDERS_MAP = _POKEMON_DATA_MAPS.get('GENDERS', {}).get('NAME_TO_IDX', {})
_MOVES_MAP = _POKEMON_DATA_MAPS.get('MOVES', {}).get('NAME_TO_IDX', {})
_EFFECTS_MAP = _POKEMON_DATA_MAPS.get('EFFECTS', {}).get('NAME_TO_IDX', {})
_SIDE_CONDITIONS_MAP = _POKEMON_DATA_MAPS.get('SIDE_CONDITIONS', {}).get('NAME_TO_IDX', {})
_FIELDS_AND_WEATHERS_MAP = _POKEMON_DATA_MAPS.get('FIELDS_AND_WEATHERS', {}).get('NAME_TO_IDX', {})

_POKEMON_DETAILS_MAP = _POKEMON_DATA_MAPS.get('POKEMON_DETAILS', {})

UNKNOWN_SPECIES_ID = _POKEMON_FORMS_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_ITEM_ID = _ITEMS_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_ABILITY_ID = _ABILITIES_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_TYPE_ID = _TYPES_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_STATUS_ID = _STATUSES_MAP.get('none', _DEFAULT_UNKNOWN_ID) # 'none' for no status
UNKNOWN_GENDER_ID = _GENDERS_MAP.get('none', _DEFAULT_UNKNOWN_ID) # 'none' for unknown/neutral gender
UNKNOWN_MOVE_ID = _MOVES_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_EFFECT_ID = _EFFECTS_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_SIDE_CONDITION_ID = _SIDE_CONDITIONS_MAP.get('none', _DEFAULT_UNKNOWN_ID)
UNKNOWN_FIELD_OR_WEATHER_ID = _FIELDS_AND_WEATHERS_MAP.get('none', _DEFAULT_UNKNOWN_ID)



# Pokemon whose names contain hyphens but are base species with no forme suffix.
# Keys are to_id_str-normalized (lowercase, no hyphens/spaces).
_HYPHENATED_BASE_SPECIES = frozenset({
    "hooh", "porygonz", "jangmoo", "hakamoo", "kommoo",
    "wochien", "chienpao", "tinglu", "chiyu",
})

def split_species_and_form(species_str: Optional[str]) -> tuple[Optional[str], Optional[str]]:
    """Splits a species string like 'Charizard-Mega-Y' into ('Charizard', 'Mega-Y').

    Handles hyphenated base species (e.g. 'Ho-Oh', 'Porygon-Z') that have no forme.
    """
    if not species_str:
        return None, None

    if to_id_str(species_str) in _HYPHENATED_BASE_SPECIES:
        return species_str, None

    parts = species_str.split('-', 1)
    if len(parts) > 1:
        # This handles cases like "Urshifu-Rapid-Strike" -> ("Urshifu", "Rapid-Strike")
        return parts[0], parts[1]
    return species_str, None

def _get_from_map_with_form_fallback(data_map: dict, base_species: str, forme: Optional[str] = None):
    """
    Retrieves a value from a map by first trying the full species-forme name,
    then falling back to just the base species name.
    """
    if not base_species:
        return None
    
    species_key = to_id_str(base_species)
    
    if forme:
        full_key = f"{species_key}-{to_id_str(forme)}"
        if full_key in data_map:
            logger.info(f"Full key: {full_key} found in data_map")
            return data_map[full_key]
    logger.info(f"Base Species: {base_species}, Species key: {species_key}, Forme: {forme}, {data_map.get(species_key)}")
    # Fallback to base species
    return data_map.get(species_key)

# --- Mapping Functions ---

def map_pokemon_form_to_id(base_species: Optional[str], forme: Optional[str] = None, gen: int = 9) -> int:
    """
    Maps a species name to its ID, prioritizing our custom mapping and falling
    back to the official Pokedex number if the custom lookup fails.
    """
    if not base_species:
        return UNKNOWN_SPECIES_ID

    # 1. Prioritize custom mapping for unique form IDs
    custom_id = _get_from_map_with_form_fallback(_POKEMON_FORMS_MAP, base_species, forme)
    if custom_id is not None and custom_id != UNKNOWN_SPECIES_ID:
        return custom_id

    # 2. Fallback to official Pokedex number from poke-env
    gen_data = get_gen_data(gen)
    pokemon_details = _get_from_map_with_form_fallback(gen_data.pokedex, base_species, forme)
    if pokemon_details and 'num' in pokemon_details and pokemon_details['num'] > 0:
        logger.debug(f"'{base_species}' not in custom map. Fell back to Pokedex ID: {pokemon_details['num']}")
        return pokemon_details['num']

    # 3. If both fail, return unknown
    logger.warning(f"Species '{base_species}' (Forme: '{forme}') not found in custom map or Pokedex. Using unknown ID.")
    return UNKNOWN_SPECIES_ID


def map_item_to_id(item_name: Optional[str]) -> int:
    """Maps an item name to its ID using _POKEMON_DATA_MAPS."""
    if not item_name:
        return UNKNOWN_ITEM_ID
    normalized_item = to_id_str(item_name)
    if normalized_item in _ITEMS_MAP:
        return _ITEMS_MAP[normalized_item]
    logger.debug(f"Item '{item_name}' (Normalized: '{normalized_item}') not found. Using unknown ID: {UNKNOWN_ITEM_ID}")
    return UNKNOWN_ITEM_ID

def map_ability_to_id(ability_name: Optional[str]) -> int:
    """Maps an ability name to its ID using _POKEMON_DATA_MAPS."""
    if not ability_name:
        return UNKNOWN_ABILITY_ID
    normalized_ability = to_id_str(ability_name)
    if normalized_ability in _ABILITIES_MAP:
        return _ABILITIES_MAP[normalized_ability]
    logger.debug(f"Ability '{ability_name}' (Normalized: '{normalized_ability}') not found. Using unknown ID: {UNKNOWN_ABILITY_ID}")
    return UNKNOWN_ABILITY_ID

def get_pokemon_ability(base_species: str, forme: Optional[str], provided_ability: Optional[str], gen: int = 9) -> Optional[str]:
    """
    Determines the ability of a Pokemon, defaulting to its primary ability if not specified.
    """
    # If an ability is provided by the parser, trust it.
    if provided_ability:
        return provided_ability

    # Otherwise, infer from GenData.
    gen_data = get_gen_data(gen)
    pokemon_details = _get_from_map_with_form_fallback(gen_data.pokedex, base_species, forme)
    
    if pokemon_details:
        abilities = pokemon_details.get('abilities', {})
        if abilities:
            # Default to the first listed ability ('0') if available.
            return abilities.get('0')

    logger.debug(f"Could not determine ability for {base_species} (Forme: {forme}). No ability will be set.")
    return None

def map_type_to_id(type_input: Optional[PokemonType | str]) -> int:
    """Maps a PokemonType enum or type name string to its ID using _POKEMON_DATA_MAPS."""
    if type_input is None:
        return UNKNOWN_TYPE_ID
    
    type_name_str: str
    if isinstance(type_input, PokemonType):
        type_name_str = type_input.name # PokemonType enum values are typically uppercase e.g. FIRE
    else: # it's a string
        type_name_str = type_input
        
    normalized_type = to_id_str(type_name_str) # Converts to lowercase id e.g. "fire"
    
    if normalized_type in _TYPES_MAP:
        return _TYPES_MAP[normalized_type]
        
    logger.debug(f"Type '{type_name_str}' (Normalized: '{normalized_type}') not found. Using unknown ID: {UNKNOWN_TYPE_ID}")
    return UNKNOWN_TYPE_ID

def get_pokemon_types(base_species: str, forme: Optional[str] = None, gen: int = 9) -> tuple[Optional[str], Optional[str]]:
    """Gets the types of a Pokemon from GenData."""
    gen_data = get_gen_data(gen)
    pokemon_details = _get_from_map_with_form_fallback(gen_data.pokedex, base_species, forme)

    if pokemon_details:
        types = pokemon_details.get("types", [])
        type1 = types[0].lower() if len(types) > 0 else None
        type2 = types[1].lower() if len(types) > 1 else None
        return type1, type2
        
    logger.warning(f"Could not find type details for species: {base_species} (Forme: {forme}) in Gen {gen}")
    return None, None

def get_base_stats(base_species: str, forme: Optional[str] = None, gen: int = 9) -> dict:
    """Gets the base stats of a Pokemon from GenData."""
    gen_data = get_gen_data(gen)
    pokemon_details = _get_from_map_with_form_fallback(gen_data.pokedex, base_species, forme)

    if pokemon_details:
        return pokemon_details.get("baseStats", {})
        
    logger.warning(f"Could not find base stats for species: {base_species} (Forme: {forme}) in Gen {gen}")
    return {}

def get_move_pp(move_name: str, gen: int = 9) -> int:
    """Gets the default PP of a move from GenData."""
    gen_data = get_gen_data(gen)
    move_id = to_id_str(move_name)
    move_details = gen_data.moves.get(move_id)
    
    if move_details:
        return move_details.get('pp', 0) * 8 / 5 # competitive PP is usually 8/5 of the base PP due to PP up/PP max
    
    logger.debug(f"Could not find PP details for move: {move_name} in Gen {gen}")
    return 0

def map_status_to_id(status_input: Optional[Status | str]) -> int:
    """Maps a Status enum or status name string to its ID using _POKEMON_DATA_MAPS."""
    if status_input is None: # No status is a valid state, maps to 'none' or UNKNOWN_STATUS_ID
        return _STATUSES_MAP.get('none', UNKNOWN_STATUS_ID) # Explicitly get 'none' for no status

    status_name_str: str
    if isinstance(status_input, Status):
        # Status enum from poke-env: BRN, FRZ, PAR, PSN, SLP, TOX
        status_name_str = status_input.name.lower() # e.g. "brn"
    else: # it's a string
        status_name_str = status_input
        
    normalized_status = to_id_str(status_name_str)

    if normalized_status in _STATUSES_MAP:
        return _STATUSES_MAP[normalized_status]
    
    logger.debug(f"Status '{status_name_str}' (Normalized: '{normalized_status}') not found. Using unknown ID: {UNKNOWN_STATUS_ID}")
    return UNKNOWN_STATUS_ID

def map_gender_to_id(gender_name: Optional[PokemonGender | str]) -> int:
    """Maps a gender name string to its ID using _POKEMON_DATA_MAPS.
    Handles 'MALE', 'FEMALE', 'NEUTRAL', or None.
    """
    if not gender_name: # Handles None or empty string
        return UNKNOWN_GENDER_ID # Or a specific ID for 'NEUTRAL' or 'NONE' if preferred
    
    # Assuming gender names in the map are like 'male', 'female', 'neutral'
    # or directly use the input if it's already in the correct format.
    # poke-env Pokemon.gender is an enum, convert to string: str(pokemon.gender)
    # The to_id_str will lowercase it.
    gender_name_str: str
    if isinstance(gender_name, PokemonGender):
        # Status enum from poke-env: BRN, FRZ, PAR, PSN, SLP, TOX
        gender_name_str = gender_name.name.lower() # e.g. "brn"
    else: # it's a string
        gender_name_str = gender_name
    normalized_gender = to_id_str(gender_name_str) 
    
    if normalized_gender in _GENDERS_MAP:
        return _GENDERS_MAP[normalized_gender]
    
    # Fallback for common representations if not directly in map
    # (e.g. if map uses "m", "f", "n" but input is "male")
    # This part depends heavily on your pkmn_mapping.json content for GENDERS
    # For simplicity, we'll rely on to_id_str and direct map lookup.
    # If your map has 'male', 'female', 'neutral', this should work.

    logger.debug(f"Gender '{gender_name}' (Normalized: '{normalized_gender}') not found. Using unknown ID: {UNKNOWN_GENDER_ID}")
    return UNKNOWN_GENDER_ID

def map_move_to_id(move_name: Optional[str]) -> int:
    """Maps a move name string to its ID using _POKEMON_DATA_MAPS."""
    if not move_name:
        return UNKNOWN_MOVE_ID
    normalized_move = to_id_str(move_name)
    if normalized_move in _MOVES_MAP:
        return _MOVES_MAP[normalized_move]
    logger.debug(f"Move '{move_name}' (Normalized: '{normalized_move}') not found. Using unknown ID: {UNKNOWN_MOVE_ID}")
    return UNKNOWN_MOVE_ID

def map_effect_to_id(effect_name: Optional[str | Effect]) -> int:
    # Assuming Effect might be an enum from poke_env if it exists, or string
    """Maps an effect name (string or Enum) to its ID using _POKEMON_DATA_MAPS."""
    if effect_name is None:
        return UNKNOWN_EFFECT_ID
    
    effect_name_str: str
    if not isinstance(effect_name, str):
        # If it's an enum (like poke_env.battle.Effect)
        effect_name_str = effect_name.name # Or effect_name.value, depending on enum
    else:
        effect_name_str = effect_name

    normalized_effect = to_id_str(effect_name_str)
    if normalized_effect in _EFFECTS_MAP:
        return _EFFECTS_MAP[normalized_effect]
    
    logger.debug(f"Effect '{effect_name_str}' (Normalized: '{normalized_effect}') not found. Using unknown ID: {UNKNOWN_EFFECT_ID}")
    return UNKNOWN_EFFECT_ID

def map_side_condition_to_id(sc_name: Optional[str | SideCondition]) -> int:
    # Assuming SideCondition might be an enum from poke_env
    """Maps a side condition name (string or Enum) to its ID using _POKEMON_DATA_MAPS."""
    if sc_name is None:
        return UNKNOWN_SIDE_CONDITION_ID

    sc_name_str: str
    if not isinstance(sc_name, str):
        # If it's an enum (like poke_env.battle.SideCondition)
        sc_name_str = sc_name.name 
    else:
        sc_name_str = sc_name
    
    normalized_sc = to_id_str(sc_name_str)
    if normalized_sc in _SIDE_CONDITIONS_MAP:
        return _SIDE_CONDITIONS_MAP[normalized_sc]

    logger.debug(f"Side Condition '{sc_name_str}' (Normalized: '{normalized_sc}') not found. Using unknown ID.")
    return UNKNOWN_SIDE_CONDITION_ID


def map_field_or_weather_to_id(effect_input: Optional[Weather | Field | str]) -> int:
    """Maps a Weather or Field enum, or an effect name string, to its ID 
    using the _FIELDS_AND_WEATHERS_MAP.
    Handles inputs like Weather.SUNNYDAY, Field.ELECTRIC_TERRAIN, or "raindance".
    """
    if effect_input is None:
        return UNKNOWN_FIELD_OR_WEATHER_ID

    effect_name_str: str
    if isinstance(effect_input, (Weather, Field)):
        effect_name_str = effect_input.name  # .name should be standard for poke_env enums
    elif isinstance(effect_input, str):
        effect_name_str = effect_input
    else:
        logger.warning(f"Invalid input type for map_field_or_weather_to_id: {type(effect_input)}. Using unknown ID.")
        return UNKNOWN_FIELD_OR_WEATHER_ID
        
    normalized_effect_name = to_id_str(effect_name_str)
    if normalized_effect_name in _FIELDS_AND_WEATHERS_MAP:
        return _FIELDS_AND_WEATHERS_MAP[normalized_effect_name]
    
    logger.debug(f"Field/Weather '{effect_name_str}' (Normalized: '{normalized_effect}') not found. Using unknown ID.")
    return UNKNOWN_FIELD_OR_WEATHER_ID

def convert_features_to_tensors(features, device):
    """
    Converts feature values (int, float, list) within a dictionary into tensors
    placed on the specified device.

    Args:
        features (dict): Dictionary of feature names to values (int, float, list).
        device (torch.device): The target device for the tensors.

    Returns:
        dict: Dictionary with the same keys but tensor values.
    """
    tensor_features = {}
    if not isinstance(features, dict):
        # Handle cases where features might not be a dict (e.g., just an ID)
        # This depends heavily on how you structure your raw token data
        # For now, assume 'features' is always the dictionary for a single token
        # If a token is just an ID (like a move ID for 'last_move'), handle appropriately
        # print(f"Warning: 'features' is not a dict: {features}. Skipping tensor conversion.")
        return features # Or handle specific cases

    for key, value in features.items():
        try:
            if isinstance(value, (int, float)):
                # Determine if it's an ID (Long) or numerical (Float)
                # Heuristic: IDs often end in '_id' or contain 'id'. Improve if needed.
                is_id = key.endswith('_id') or 'id' in key.lower()
                is_index = key.endswith('_idx') or 'index' in key.lower()

                if is_id or is_index or isinstance(value, int):
                    # Ensure IDs/Indices are LongTensors for nn.Embedding
                    # Use torch.as_tensor to avoid unnecessary copies if already tensor
                    tensor_features[key] = torch.as_tensor([value], dtype=torch.long, device=device)
                else:
                    tensor_features[key] = torch.as_tensor([value], dtype=torch.float, device=device)

            elif isinstance(value, list):
                # Determine dtype based on content or key name (simple heuristic)
                # Ensure list is not empty
                if not value:
                    # Handle empty lists - maybe default tensor, maybe error?
                    # Let's create an empty float tensor, might need adjustment
                    print(f"Warning: Empty list encountered for key '{key}'. Creating empty float tensor.")
                    tensor_features[key] = torch.empty((0,), dtype=torch.float, device=device)
                    continue

                is_id_list = key.endswith('_ids')
                is_int_list = all(isinstance(x, int) for x in value)

                if is_id_list or is_int_list:
                    # Check if elements look like IDs (large ints) or categorical indices
                    # This is tricky; might need specific key checks
                    dtype = torch.long
                else: # Assume numerical otherwise
                    dtype = torch.float

                tensor_features[key] = torch.tensor(value, dtype=dtype, device=device)

            elif isinstance(value, torch.Tensor):
                # If already a tensor, just move to the correct device
                tensor_features[key] = value.to(device)
            elif value is None:
                # Handle None values - skip or create a placeholder if needed by downstream processor
                tensor_features[key] = None # Or a specific tensor representation of None
            else:
                print(f"Warning: Unhandled feature type for key '{key}': {type(value)}. Skipping.")
                tensor_features[key] = None # Or raise error

        except Exception as e:
            print(f"Error converting feature '{key}' (value: {value}): {e}")
            # Decide how to handle errors: skip, raise, return default
            tensor_features[key] = None # Skip problematic feature

    return tensor_features

def safe_get(data_dict, key, default_value):
    """
    Gets a value from a dict, returning default if key is missing or value is None,
    or if the value is an empty tensor.
    Ensures the default value is returned on the correct device if it's a tensor.
    """
    val = data_dict.get(key, default_value)

    if val is None:
        return default_value

    # Ensure the default value tensor is used if the retrieved value is an empty tensor
    if isinstance(val, torch.Tensor) and val.numel() == 0:
        if isinstance(default_value, torch.Tensor):
            # Ensure default tensor is on the same device as other tensors might be
            # This assumes data_dict values might have device info, otherwise defaults to CPU/CUDA
            try:
                device = next(iter(v for v in data_dict.values() if isinstance(v, torch.Tensor))).device
                return default_value.to(device)
            except (StopIteration, AttributeError):
                 # No other tensors or default isn't a tensor, return as is
                return default_value
        else:
            # Default is not a tensor, return it directly
            return default_value

    # Handle device placement if the retrieved value is a tensor and default is not
    if isinstance(val, torch.Tensor) and not isinstance(default_value, torch.Tensor):
        # We might want the returned tensor on a specific device
        pass # Let the caller handle device placement in this case

    return val