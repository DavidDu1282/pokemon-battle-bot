# pokemon_ai/feature_extractors.py
import torch

from . import config, utils

from typing import Dict, Optional, Set, Any

from poke_env.environment.side_condition import SideCondition as PokeEnvSideCondition
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.battle import Battle
from poke_env.environment.weather import Weather
from poke_env.environment.field import Field
from poke_env.environment.status import Status # Main status conditions
from poke_env.environment.effect import Effect
# Volatile statuses like confusion are often handled via pokemon.effects or specific attributes

# Import constants from config that are used by these functions
# These were defined in the "Additions/Modifications for config.py" section
# e.g., MIN_STAT_BOOST, MAX_STAT_BOOST, RANGE_STAT_BOOST,
#       MAX_STANDARD_WEATHER_DURATION, MAX_FIELD_EFFECT_DURATION, etc.


def _extract_pokemon_features(pokemon: Optional[Pokemon], is_active: bool, is_opponent: bool) -> Dict[str, Any]:
    features = {}
    if pokemon is None: # Handles empty bench slots or initially unknown opponent Pokemon
        # Populate with padding IDs for all categorical features
        features["pokemon_form_id"] = config.PADDING_IDX
        features["item_id"] = config.PADDING_IDX
        features["ability_id"] = config.PADDING_IDX
        features["type1_id"] = config.PADDING_IDX
        features["type2_id"] = config.PADDING_IDX
        features["status_id"] = config.PADDING_IDX
        features["gender_id"] = config.PADDING_IDX
        for i in range(1, 5):
            features[f"move{i}_id"] = config.PADDING_IDX

        # Populate with neutral values for numerical features
        numerical_keys_to_use = config.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if is_active else config.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS
        for key in numerical_keys_to_use:
            if key == "stats_normalized":
                features[key] = [0.0] * len(config.STAT_ORDER)  # 6 stats
            elif key == "boosts_normalized":
                features[key] = [0.0] * len(config.BOOST_ORDER)  # 6 boosts
            elif key == "pp_fractions":
                features[key] = [0.0] * 4  # 4 moves
            else:
                features[key] = 0.0
        return features

    # Categorical
    features["pokemon_form_id"] = utils.map_pokemon_form_to_id(pokemon.species, pokemon.pokemondb_forme if hasattr(pokemon, 'pokemondb_forme') else None)
    features["item_id"] = utils.map_item_to_id(pokemon.item)
    features["ability_id"] = utils.map_ability_to_id(pokemon.ability)
    features["type1_id"] = utils.map_type_to_id(pokemon.type_1)
    features["type2_id"] = utils.map_type_to_id(pokemon.type_2)
    features["status_id"] = utils.map_status_to_id(pokemon.status)
    features["gender_id"] = utils.map_gender_to_id(str(pokemon.gender) if pokemon.gender else None)

    if is_active:
        # Guard against pokemon.moves or pokemon.moves.values() not being iterable/callable as expected
        current_pokemon_moves = {}
        if hasattr(pokemon, 'moves') and pokemon.moves is not None:
            if callable(getattr(pokemon.moves, 'values', None)):
                try:
                    # Attempt to get move values, ensure it's iterable
                    move_values = pokemon.moves.values()
                    if hasattr(move_values, '__iter__'):
                        current_pokemon_moves = {move.id: move for move in move_values if hasattr(move, 'id')} # Reconstruct roughly
                    elif isinstance(pokemon.moves, dict): # If .moves was a dict directly
                        current_pokemon_moves = pokemon.moves
                except Exception:
                    pass # Fallback to empty dict if .values() fails or is not iterable
            elif isinstance(pokemon.moves, dict): # If .moves is a dict but .values is not callable (unlikely for dict)
                current_pokemon_moves = pokemon.moves

        for i, move in enumerate(current_pokemon_moves.values()):
            if i < 4:
                features[f"move{i+1}_id"] = utils.map_move_to_id(move.id if hasattr(move, 'id') and move.id else None)
        for i in range(len(current_pokemon_moves), 4): # Pad remaining move slots
            features[f"move{i+1}_id"] = config.PADDING_IDX
    else: # Not active (bench Pokemon)
        for i in range(1, 5): # Correct indices for moves 1 through 4
            features[f"move{i}_id"] = config.PADDING_IDX # Use f"move{i}_id" not f"move{i+1}_id"

    # Numerical Features
    numerical_keys_for_context = config.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if is_active else config.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS

    # Initialize all expected numerical features that might not be explicitly set below
    # This ensures all keys expected by the NumericalProcessor are present.
    for key in numerical_keys_for_context:
        if key not in features: # Only initialize if not already (e.g. by None block or categorical)
            if key == "stats_normalized":
                features[key] = [0.0] * len(config.STAT_ORDER)
            elif key == "boosts_normalized":
                features[key] = [0.0] * len(config.BOOST_ORDER)
            elif key == "pp_fractions": # Should be handled by active/non-active logic
                if key not in features : features[key] = [0.0] * 4
            elif key == "hp_fraction" or key == "level_normalized":
                pass # These are always set below
            else: # Other generic numerical features / effect flags
                features[key] = 0.0


    # Populate core numerical features
    features["hp_fraction"] = pokemon.current_hp_fraction
    features["level_normalized"] = pokemon.level / 100.0

    # Stats
    base_stats_vector = []
    for stat_name in config.STAT_ORDER: # STAT_ORDER should be ['hp', 'atk', 'def', 'spa', 'spd', 'spe']
        # It's usually better to normalize stats. Example: (current_stat / max_possible_stat)
        # or (current_stat / base_stat) if it makes sense. For now, let's use base_stats scaled.
        # Assuming pokemon.base_stats and pokemon.stats are available
        # A common approach is (pokemon.stats[stat_name] / (pokemon.base_stats[stat_name] * 2)) or similar.
        # For simplicity, using base_stats scaled by 255, common in some datasets. Adjust if needed.
        base_stat_val = pokemon.base_stats.get(stat_name, 0) # Default to 0 if stat missing
        base_stats_vector.append(base_stat_val / 255.0) # Simple normalization
    features["stats_normalized"] = base_stats_vector # List of 6 floats

    # Boosts
    boost_vector = []
    for boost_name in config.BOOST_ORDER: # BOOST_ORDER includes 'accuracy', 'evasion'
        boost_val = pokemon.boosts.get(boost_name, 0) # Default to 0 if boost missing
        boost_vector.append((boost_val - config.MIN_STAT_BOOST) / config.RANGE_STAT_BOOST)
    features["boosts_normalized"] = boost_vector # List of 6 floats

    if is_active and "pp_fractions" in numerical_keys_for_context:
        pp_fractions = []
        moves_list = list(pokemon.moves.values())
        for i in range(4): # Max 4 moves
            if i < len(moves_list):
                move = moves_list[i]
                pp_fractions.append(move.current_pp / max(1, move.max_pp) if move and move.max_pp > 0 else 0.0)
            else:
                pp_fractions.append(0.0) # Pad if fewer than 4 moves
        features["pp_fractions"] = pp_fractions
    elif "pp_fractions" in numerical_keys_for_context: # Bench pokemon might still need this key
            features["pp_fractions"] = [0.0] * 4


    # Process effects (most will be binary flags, perish song is special)
    # This ensures all effect keys from POKEMON_EFFECT_FEATURE_KEYS are present
    for effect_key in config.POKEMON_EFFECT_FEATURE_KEYS:
        if effect_key in numerical_keys_for_context: # Ensure the processor for this context expects this key
            value_to_assign = 0.0 # Default for flags

            if effect_key == "effect_perish_song_turns_norm":
                perish_val = 0 # Default if no perish song effect
                for effect_obj in pokemon.effects:
                    if effect_obj == Effect.PERISH3: perish_val = 3; break
                    elif effect_obj == Effect.PERISH2: perish_val = 2; break
                    elif effect_obj == Effect.PERISH1: perish_val = 1; break
                    elif effect_obj == Effect.PERISH0: perish_val = 0; break # Explicitly 0
                value_to_assign = perish_val / config.MAX_PERISH_SONG_TURNS
            else:
                # Check simple flag effects based on EFFECT_ENUM_TO_FEATURE_KEY_MAP
                # This map links poke-env Effect enums to our feature keys
                for poke_env_effect_enum, mapped_key_or_info in config.EFFECT_ENUM_TO_FEATURE_KEY_MAP.items():
                    # Ensure the map entry corresponds to the current effect_key we are processing
                    actual_key_from_map = mapped_key_or_info if isinstance(mapped_key_or_info, str) else mapped_key_or_info.get("key")
                    if actual_key_from_map == effect_key:
                        if poke_env_effect_enum in pokemon.effects:
                            value_to_assign = 1.0
                            break # Found the effect, set to 1.0 and stop searching for this key
            
            features[effect_key] = value_to_assign

    return features

def _extract_side_features(battle_side_conditions: Dict[PokeEnvSideCondition, int], opponent_side: bool) -> Dict[str, Any]:
    features = {}
    prefix = config.OPPONENT_SIDE_PREFIX if opponent_side else config.PLAYER_SIDE_PREFIX
    
    for sc_enum, proc_info in config.SIDE_CONDITION_PROCESSING_MAP.items():
        key = prefix + proc_info["key"]
        val = 0.0
        if sc_enum in battle_side_conditions:
            if proc_info["type"] == "binary":
                val = 1.0
            elif proc_info["type"] == "layers":
                val = battle_side_conditions[sc_enum] / proc_info["max_value"]
            elif proc_info["type"] == "duration": # Duration is usually number of turns
                # poke-env stores side condition counts as integers (e.g. turns for screens)
                val = battle_side_conditions[sc_enum] / proc_info["max_value"]
        features[key] = min(max(val, 0.0), 1.0) # Clip to [0,1]
    return features

def _extract_field_weather_features(battle: Battle) -> Dict[str, Any]:
    features = {}

    # --- Determine Active Weather and its ID ---
    current_weather_enum = next(iter(battle.weather)) if battle.weather else None
    features["active_weather_id"] = utils.map_field_or_weather_to_id(current_weather_enum)

    # --- Determine Active Terrain and its ID ---
    # Assuming battle.field keys are Field enums. This gets the first one if multiple exist (e.g. from a custom game).
    # Standard play usually has one active terrain.
    current_terrain_enum = next(iter(battle.field)) if battle.field else None
    features["active_terrain_id"] = utils.map_field_or_weather_to_id(current_terrain_enum)

    # --- Process Durations and Presence Flags from config map ---
    # Initialize all keys from the map to ensure they exist in the output features
    for info in config.FIELD_AND_WEATHER_PROCESSING_MAP.values():
        if "key_presence" in info:
            features[info["key_presence"]] = 0.0
        if info.get("source_enum_type") == "Field" and "key_duration" in info:
            features[info["key_duration"]] = 0.0
    features["current_weather_duration_normalized"] = 0.0 # Ensure this is also initialized

    # Populate weather presence and duration
    if current_weather_enum:
        weather_processing_info = config.FIELD_AND_WEATHER_PROCESSING_MAP.get(current_weather_enum)
        if weather_processing_info and "key_presence" in weather_processing_info:
            features[weather_processing_info["key_presence"]] = 1.0
        
        # Handle weather duration
        # poke-env's battle.weather is Dict[Weather, int], where int is turns remaining (-1 for infinite)
        weather_turns = battle.weather[current_weather_enum]
        if weather_turns == -1: # Infinite weather
            features["current_weather_duration_normalized"] = 1.0
        elif weather_turns > 0:
            # Try to find specific max_value from config if available for this weather, else use general max
            max_duration = config.MAX_STANDARD_WEATHER_DURATION # Default
            if weather_processing_info and "max_value" in weather_processing_info: # Should exist for weathers with duration
                max_duration = weather_processing_info["max_value"] 
            elif weather_processing_info and weather_processing_info.get("type") == "weather_condition":
                # If type is weather_condition but no max_value, use standard. Max value may not be in FIELD_AND_WEATHER_PROCESSING_MAP for weather, only field effects.
                pass # Keep standard max_duration

            features["current_weather_duration_normalized"] = min(max(weather_turns / max_duration, 0.0), 1.0)

    # Populate field effect presence and durations
    for field_enum_from_battle, field_turns in battle.field.items(): # Iterate through active field effects
        field_processing_info = config.FIELD_AND_WEATHER_PROCESSING_MAP.get(field_enum_from_battle)
        if field_processing_info:
            if "key_presence" in field_processing_info:
                features[field_processing_info["key_presence"]] = 1.0
            if field_processing_info.get("source_enum_type") == "Field" and "key_duration" in field_processing_info:
                max_duration = field_processing_info.get("max_value", config.MAX_FIELD_EFFECT_DURATION)
                if field_turns > 0:
                    features[field_processing_info["key_duration"]] = min(max(field_turns / max_duration, 0.0), 1.0)
        # If current_terrain_enum was this field_enum_from_battle, its presence is already captured by active_terrain_id and specific presence key.

    return features

def _extract_request_features(battle: Battle) -> Dict[str, Any]:
    features = {}
    rd = battle.request_json # The request dictionary
    
    for _, proc_info in config.REQUEST_PROCESSING_MAP.items():
        key = proc_info["key"]
        val = proc_info.get("default_value", 0.0)
        
        if "source_lambda" in proc_info:
            try:
                val = proc_info["source_lambda"](rd)
            except Exception as e:
                # print(f"Warning: Lambda error for request key {key}: {e}")
                pass # Keep default
        elif "source_path" in proc_info:
            current_val = rd
            try:
                for p_key in proc_info["source_path"]:
                    if isinstance(current_val, list) and isinstance(p_key, int) and 0 <= p_key < len(current_val):
                        current_val = current_val[p_key]
                    elif isinstance(current_val, dict):
                        current_val = current_val.get(p_key)
                    else:
                        current_val = None; break
                if current_val is not None:
                    if proc_info["type"] == "boolean_to_float": val = float(bool(current_val))
                    elif proc_info["type"] == "direct_float": val = float(current_val)
                    # Add other types if needed
            except Exception:
                    pass # Keep default
        
        if proc_info.get("type") == "count_normalized" and "normalization_factor" in proc_info:
            val = val / proc_info["normalization_factor"]

        features[key] = min(max(float(val), 0.0), 1.0) # Ensure float and clip
    return features

def _extract_structured_features(battle: Battle) -> Dict[str, Any]:
    """
    High-level orchestrator for extracting all features from the Battle object.
    """
    extracted = {}

    # Player Active Pokemon
    extracted['p1_active'] = _extract_pokemon_features(battle.active_pokemon, is_active=True, is_opponent=False)
    
    # Opponent Active Pokemon
    extracted['p2_active'] = _extract_pokemon_features(battle.opponent_active_pokemon, is_active=True, is_opponent=True)

    # Player Bench Pokemon
    p1_bench_list = []
    active_p1_species = battle.active_pokemon.species if battle.active_pokemon else None
    for pkmn in battle.team.values():
        if pkmn.species != active_p1_species or len(p1_bench_list) == sum(1 for p in battle.team.values() if p.species == active_p1_species) -1: # Crude way to skip active if multiple of same species
                if pkmn != battle.active_pokemon : # Proper check
                    p1_bench_list.append(_extract_pokemon_features(pkmn, is_active=False, is_opponent=False))
    
    num_bench_needed = config.MAX_TEAM_SIZE - 1
    while len(p1_bench_list) < num_bench_needed:
        p1_bench_list.append(_extract_pokemon_features(None, is_active=False, is_opponent=False)) # Pad with None
    extracted['p1_bench'] = p1_bench_list[:num_bench_needed]


    # Opponent Bench Pokemon
    p2_bench_list = []
    active_p2_species = battle.opponent_active_pokemon.species if battle.opponent_active_pokemon else None

    # poke-env's battle.opponent_team might be empty or sparsely populated until Pokemon are revealed.
    # We need to fill up to MAX_TEAM_SIZE - 1 slots.
    known_opponent_bench = [pkmn for pkmn in battle.opponent_team.values() if pkmn != battle.opponent_active_pokemon]
    for pkmn in known_opponent_bench:
        p2_bench_list.append(_extract_pokemon_features(pkmn, is_active=False, is_opponent=True))
    
    while len(p2_bench_list) < num_bench_needed:
        p2_bench_list.append(_extract_pokemon_features(None, is_active=False, is_opponent=True)) # Pad with None
    extracted['p2_bench'] = p2_bench_list[:num_bench_needed]

    # Side Conditions
    extracted['p1_side'] = _extract_side_features(battle.side_conditions, opponent_side=False)
    extracted['p2_side'] = _extract_side_features(battle.opponent_side_conditions, opponent_side=True)
    
    # Field and Weather
    extracted['field'] = _extract_field_weather_features(battle)
    
    # Request information
    extracted['request'] = _extract_request_features(battle)

    return extracted