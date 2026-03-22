# pokemon_ai/utils/feature_extractors.py
from pokemon_ai.config import settings
from pokemon_ai.utils import utils
from pokemon_ai.utils.damage_calculator import damage_calculator
from pokemon_ai.utils.battle_utils import calculate_type_effectiveness, estimate_move_damage

from typing import Dict, Optional, Set, Any, Union

from poke_env.battle.side_condition import SideCondition as PokeEnvSideCondition
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.battle import Battle
from poke_env.battle.weather import Weather
from poke_env.battle.field import Field
from poke_env.battle.status import Status 
from poke_env.battle.effect import Effect
import logging

logger = logging.getLogger(__name__)

def _extract_pokemon_features(pokemon: Optional[Pokemon], is_active: bool, is_opponent: bool, dmg_calc: damage_calculator, battle: Optional[Battle] = None) -> Dict[str, Any]:
    features = {}
    if pokemon is None: # Handles empty bench slots or initially unknown opponent Pokemon
        # Populate with padding IDs for all categorical features
        features["pokemon_form_id"] = settings.PADDING_IDX
        features["item_id"] = settings.PADDING_IDX
        features["ability_id"] = settings.PADDING_IDX
        features["type1_id"] = settings.PADDING_IDX
        features["type2_id"] = settings.PADDING_IDX
        features["status_id"] = settings.PADDING_IDX
        features["gender_id"] = settings.PADDING_IDX
        for i in range(1, 5):
            features[f"move{i}_id"] = settings.PADDING_IDX

        # Populate with neutral values for numerical features
        numerical_keys_to_use = settings.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if is_active else settings.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS
        for key in numerical_keys_to_use:
            if key == "stats_normalized":
                features[key] = [0.0] * len(settings.STAT_ORDER)  # 6 stats
            elif key == "boosts_normalized":
                features[key] = [0.0] * len(settings.BOOST_ORDER)  # 6 boosts
            elif key == "pp_fractions":
                features[key] = [0.0] * 4  # 4 moves
            elif key.startswith("damage_to_opponent_"):
                features[key] = 0.0  # Initialize damage features to 0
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
    features["gender_id"] = utils.map_gender_to_id(pokemon.gender)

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
            features[f"move{i+1}_id"] = settings.PADDING_IDX
    else: # Not active (bench Pokemon)
        for i in range(1, 5): # Correct indices for moves 1 through 4
            features[f"move{i}_id"] = settings.PADDING_IDX # Use f"move{i}_id" not f"move{i+1}_id"

    # Numerical Features
    numerical_keys_for_context = settings.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if is_active else settings.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS

    # Initialize all expected numerical features that might not be explicitly set below
    # This ensures all keys expected by the NumericalProcessor are present.
    for key in numerical_keys_for_context:
        if key not in features: # Only initialize if not already (e.g. by None block or categorical)
            if key == "stats_normalized":
                features[key] = [0.0] * len(settings.STAT_ORDER)
            elif key == "boosts_normalized":
                features[key] = [0.0] * len(settings.BOOST_ORDER)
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
    for stat_name in settings.STAT_ORDER: # STAT_ORDER should be ['hp', 'atk', 'def', 'spa', 'spd', 'spe']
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
    for boost_name in settings.BOOST_ORDER: # BOOST_ORDER includes 'accuracy', 'evasion'
        boost_val = pokemon.boosts.get(boost_name, 0) # Default to 0 if boost missing
        boost_vector.append((boost_val - settings.MIN_STAT_BOOST) / settings.RANGE_STAT_BOOST)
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
        logger.debug(f"PP fractions for {pokemon.species}: {pp_fractions}")
    elif "pp_fractions" in numerical_keys_for_context: # Bench pokemon might still need this key
            features["pp_fractions"] = [0.0] * 4


    # Process effects (most will be binary flags, perish song is special)
    # This ensures all effect keys from POKEMON_EFFECT_FEATURE_KEYS are present
    for effect_key in settings.POKEMON_EFFECT_FEATURE_KEYS:
        if effect_key in numerical_keys_for_context: # Ensure the processor for this context expects this key
            value_to_assign = 0.0 # Default for flags

            if effect_key == "effect_perish_song_turns_norm":
                perish_val = 0 # Default if no perish song effect
                for effect_obj in pokemon.effects:
                    if effect_obj == Effect.PERISH3: perish_val = 3; break
                    elif effect_obj == Effect.PERISH2: perish_val = 2; break
                    elif effect_obj == Effect.PERISH1: perish_val = 1; break
                    elif effect_obj == Effect.PERISH0: perish_val = 0; break # Explicitly 0
                value_to_assign = perish_val / settings.MAX_PERISH_SONG_TURNS
            else:
                # Check simple flag effects based on EFFECT_ENUM_TO_FEATURE_KEY_MAP
                # This map links poke-env Effect enums to our feature keys
                for poke_env_effect_enum, mapped_key_or_info in settings.EFFECT_ENUM_TO_FEATURE_KEY_MAP.items():
                    # Ensure the map entry corresponds to the current effect_key we are processing
                    actual_key_from_map = mapped_key_or_info if isinstance(mapped_key_or_info, str) else mapped_key_or_info.get("key")
                    if actual_key_from_map == effect_key:
                        if poke_env_effect_enum in pokemon.effects:
                            value_to_assign = 1.0
                            break # Found the effect, set to 1.0 and stop searching for this key
            
            features[effect_key] = value_to_assign

    # Add damage features if this is an active Pokémon and we have battle context
    if is_active and battle is not None:
        
        damage_features = dmg_calc.get_damage_features(battle, is_player=not is_opponent)
        features.update(damage_features)

    return features

def _extract_side_features(battle_side_conditions: Dict[PokeEnvSideCondition, int], opponent_side: bool) -> Dict[str, Any]:
    features = {}
    prefix = settings.OPPONENT_SIDE_PREFIX if opponent_side else settings.PLAYER_SIDE_PREFIX
    
    for sc_enum, proc_info in settings.SIDE_CONDITION_PROCESSING_MAP.items():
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
    # Find the first terrain effect in the fields
    current_terrain_enum = None
    for field_enum in battle.fields:
        if field_enum in [Field.ELECTRIC_TERRAIN, Field.GRASSY_TERRAIN, Field.MISTY_TERRAIN, Field.PSYCHIC_TERRAIN]:
            current_terrain_enum = field_enum
            break
    features["active_terrain_id"] = utils.map_field_or_weather_to_id(current_terrain_enum)

    # --- Process Durations and Presence Flags from config map ---
    # Initialize all keys from the map to ensure they exist in the output features
    for info in settings.FIELD_AND_WEATHER_PROCESSING_MAP.values():
        if "key_presence" in info:
            features[info["key_presence"]] = 0.0
        if info.get("source_enum_type") == "Field" and "key_duration" in info:
            features[info["key_duration"]] = 0.0
    features["current_weather_duration_normalized"] = 0.0

    # Populate weather presence and duration
    if current_weather_enum:
        weather_processing_info = settings.FIELD_AND_WEATHER_PROCESSING_MAP.get(current_weather_enum)
        if weather_processing_info and "key_presence" in weather_processing_info:
            features[weather_processing_info["key_presence"]] = 1.0
        
        # Handle weather duration
        weather_turns = battle.weather[current_weather_enum]
        if weather_turns == -1: # Infinite weather
            features["current_weather_duration_normalized"] = 1.0
        elif weather_turns > 0:
            max_duration = settings.MAX_STANDARD_WEATHER_DURATION
            if weather_processing_info and "max_value" in weather_processing_info:
                max_duration = weather_processing_info["max_value"]
            features["current_weather_duration_normalized"] = min(max(weather_turns / max_duration, 0.0), 1.0)

    # Populate field effect presence and durations
    for field_enum_from_battle, field_turns in battle.fields.items():
        field_processing_info = settings.FIELD_AND_WEATHER_PROCESSING_MAP.get(field_enum_from_battle)
        if field_processing_info:
            if "key_presence" in field_processing_info:
                features[field_processing_info["key_presence"]] = 1.0
            if field_processing_info.get("source_enum_type") == "Field" and "key_duration" in field_processing_info:
                max_duration = field_processing_info.get("max_value", settings.MAX_FIELD_EFFECT_DURATION)
                if field_turns > 0:
                    features[field_processing_info["key_duration"]] = min(max(field_turns / max_duration, 0.0), 1.0)

    return features

def _extract_request_features(battle: Battle) -> Dict[str, Any]:
    features = {}
    
    # Process available moves for the active Pokemon
    our_moves = battle.available_moves if battle.available_moves else []
    features["request_num_available_moves"] = len(our_moves) / 4.0  # Normalize by max moves (4)
    
    # Process available switches
    our_switches = battle.available_switches if battle.available_switches else []
    features["request_num_available_switches"] = len(our_switches) / (settings.MAX_TEAM_SIZE - 1)  # Normalize by max possible switches
    
    # Process gimmick flags
    # These are List[bool] or List[bool|PokemonType] for each active Pokemon
    # We only care about our active Pokemon (first element)
    features["request_can_mega_evolve"] = float(battle.can_mega_evolve if battle.can_mega_evolve else False)
    features["request_can_z_move"] = float(battle.can_z_move if battle.can_z_move else False)
    features["request_can_dynamax"] = float(battle.can_dynamax if battle.can_dynamax else False)
    
    # For tera, we need to check if it's a bool or PokemonType
    tera_value = battle.can_tera if battle.can_tera else False
    if isinstance(tera_value, bool):
        features["request_can_terastallize"] = float(tera_value)
        features["request_tera_type"] = 0.0  # No type if can't tera
    else:
        features["request_can_terastallize"] = 1.0  # Can tera
        features["request_tera_type"] = utils.map_type_to_id(tera_value) / utils.NUM_TYPES  # Normalize type ID
    
    # Force switch flag
    features["request_is_force_switch"] = float(battle.force_switch)
    
    # Initialize any missing keys from REQUEST_PROCESSING_MAP with default values
    for info in settings.REQUEST_PROCESSING_MAP.values():
        key = info["key"]
        if key not in features:
            features[key] = info.get("default_value", 0.0)
    
    return features

def _extract_structured_features(battle: Battle, dmg_calc: damage_calculator) -> Dict[str, Any]:
    """
    High-level orchestrator for extracting all features from the Battle object.
    """
    extracted = {}

    # Player Active Pokemon
    extracted['p1_active'] = _extract_pokemon_features(battle.active_pokemon, is_active=True, is_opponent=False, dmg_calc=dmg_calc, battle=battle)
    
    # Opponent Active Pokemon
    extracted['p2_active'] = _extract_pokemon_features(battle.opponent_active_pokemon, is_active=True, is_opponent=True, dmg_calc=dmg_calc, battle=battle)

    # Player Bench Pokemon
    p1_bench_list = []
    active_p1_species = battle.active_pokemon.species if battle.active_pokemon else None
    for pkmn in battle.team.values():
        if pkmn.species != active_p1_species or len(p1_bench_list) == sum(1 for p in battle.team.values() if p.species == active_p1_species) -1: # Crude way to skip active if multiple of same species
                if pkmn != battle.active_pokemon : # Proper check
                    p1_bench_list.append(_extract_pokemon_features(pkmn, is_active=False, is_opponent=False, dmg_calc=dmg_calc, battle=battle))
    
    num_bench_needed = settings.MAX_TEAM_SIZE - 1
    while len(p1_bench_list) < num_bench_needed:
        p1_bench_list.append(_extract_pokemon_features(None, is_active=False, is_opponent=False, dmg_calc=dmg_calc, battle=battle)) # Pad with None
    extracted['p1_bench'] = p1_bench_list[:num_bench_needed]


    # Opponent Bench Pokemon
    p2_bench_list = []
    active_p2_species = battle.opponent_active_pokemon.species if battle.opponent_active_pokemon else None

    # poke-env's battle.opponent_team might be empty or sparsely populated until Pokemon are revealed.
    # We need to fill up to MAX_TEAM_SIZE - 1 slots.
    known_opponent_bench = [pkmn for pkmn in battle.opponent_team.values() if pkmn != battle.opponent_active_pokemon]
    for pkmn in known_opponent_bench:
        p2_bench_list.append(_extract_pokemon_features(pkmn, is_active=False, is_opponent=True, dmg_calc=dmg_calc, battle=battle))
    
    while len(p2_bench_list) < num_bench_needed:
        p2_bench_list.append(_extract_pokemon_features(None, is_active=False, is_opponent=True, dmg_calc=dmg_calc, battle=battle)) # Pad with None
    extracted['p2_bench'] = p2_bench_list[:num_bench_needed]

    # Side Conditions
    extracted['p1_side'] = _extract_side_features(battle.side_conditions, opponent_side=False)
    extracted['p2_side'] = _extract_side_features(battle.opponent_side_conditions, opponent_side=True)
    
    # Field and Weather
    extracted['field'] = _extract_field_weather_features(battle)
    
    # Request information
    extracted['request'] = _extract_request_features(battle)

    return extracted

def extract_features_unified(source: Union[Battle, Dict[str, Any]], dmg_calc: damage_calculator) -> Dict[str, Any]:
    """
    Unified feature extraction that works with both Battle objects and parsed replay dictionaries.
    
    Args:
        source: Either a poke-env Battle object or a parsed replay state dictionary
        dmg_calc: Damage calculator instance
        
    Returns:
        Structured features dictionary in the same format as _extract_structured_features
    """
    if isinstance(source, Battle):
        # Use existing Battle-based extraction
        return _extract_structured_features(source, dmg_calc)
    elif isinstance(source, dict):
        # Extract from parsed replay format
        return _extract_structured_features_from_parsed(source, dmg_calc)
    else:
        raise ValueError(f"Unsupported source type: {type(source)}")


def _extract_structured_features_from_parsed(parsed_state: Dict[str, Any], dmg_calc: damage_calculator) -> Dict[str, Any]:
    """
    Extracts features from a nested dictionary from parsed replays, making it
    compatible with the structure expected by the GameStateInputProcessor.
    This version is robustly designed to handle team preview states (no active Pokemon)
    and ensure correct padding/truncation of the bench.
    """
    extracted = {}
    is_team_preview = parsed_state.get('request', {}).get('teamPreview', False)
    
    for player_tag in ['p1', 'p2']:
        player_state = parsed_state.get(f'{player_tag}_state', {})
        team_data = player_state.get('team', {})
        is_opponent = (player_tag == 'p2')

        active_pokemon_data = None
        bench_pokemon_data_list = []

        # At team preview, the entire team is on the "bench".
        # Otherwise, find the active and separate the actual bench.
        if is_team_preview:
            bench_pokemon_data_list = list(team_data.values())
        else:
            for pokemon_dict in team_data.values():
                if pokemon_dict.get('active', False):
                    active_pokemon_data = pokemon_dict
                else:
                    bench_pokemon_data_list.append(pokemon_dict)

        # Process the single active Pokemon (or None if team preview)
        active_key = f'{player_tag}_active'
        is_active_pokemon = active_pokemon_data is not None
        extracted[active_key] = _extract_pokemon_features_from_parsed(
            active_pokemon_data, is_active=is_active_pokemon, is_opponent=is_opponent, dmg_calc=dmg_calc, parsed_state=parsed_state
        )

        # Process the list of bench Pokemon
        bench_features = [
            _extract_pokemon_features_from_parsed(p_data, is_active=False, is_opponent=is_opponent, dmg_calc=dmg_calc, parsed_state=parsed_state)
            for p_data in bench_pokemon_data_list
        ]

        # --- Correctly pad or truncate the bench to the required size ---
        # The bench should now accommodate all 6 Pokemon.
        num_bench_needed = settings.MAX_TEAM_SIZE # Should be 6
        final_bench_features = bench_features[:num_bench_needed]

        # Add padding tokens if the bench is smaller than required (e.g., standard battle)
        while len(final_bench_features) < num_bench_needed:
            final_bench_features.append(
                _extract_pokemon_features_from_parsed(None, is_active=False, is_opponent=is_opponent, dmg_calc=dmg_calc, parsed_state=parsed_state)
            )
        
        bench_key = f'{player_tag}_bench'
        extracted[bench_key] = final_bench_features

        # Process side conditions
        side_key = f'{player_tag}_side'
        extracted[side_key] = _extract_side_features_from_parsed(player_state, opponent_side=is_opponent)

    # Process shared field and request states
    field_state = parsed_state.get('field_state', {})
    extracted['field'] = _extract_field_weather_features_from_parsed(field_state)
    extracted['request'] = _extract_request_features_from_parsed(parsed_state)

    return extracted

def _extract_pokemon_features_from_parsed(pokemon_data: Optional[Dict[str, Any]], is_active: bool, is_opponent: bool, dmg_calc: damage_calculator, parsed_state: Dict[str, Any]) -> Dict[str, Any]:
    """
    Extract Pokemon features from parsed replay data instead of poke-env Pokemon objects.
    
    Args:
        pokemon_data: Parsed Pokemon data dictionary, or None for empty slot
        is_active: Whether this is an active Pokemon
        is_opponent: Whether this is an opponent's Pokemon
        dmg_calc: Damage calculator instance
        parsed_state: The parsed state dictionary containing 'gen'
        
    Returns:
        Features dictionary compatible with ModularFeatureProcessor
    """
    features = {}
    
    if pokemon_data is None:
        # Correctly populate with padding for all expected keys when no Pokemon is present
        features["pokemon_form_id"] = settings.PADDING_IDX
        features["item_id"] = settings.PADDING_IDX
        features["ability_id"] = settings.PADDING_IDX
        features["type1_id"] = settings.PADDING_IDX
        features["type2_id"] = settings.PADDING_IDX
        features["status_id"] = settings.PADDING_IDX
        features["gender_id"] = settings.PADDING_IDX
        for i in range(1, 5):
            features[f"move{i}_id"] = settings.PADDING_IDX
        
        # Populate with neutral values for numerical features
        numerical_keys_to_use = settings.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if is_active else settings.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS
        for key in numerical_keys_to_use:
            if key == "stats_normalized":
                features[key] = [0.0] * len(settings.STAT_ORDER)
            elif key == "boosts_normalized":
                features[key] = [0.0] * len(settings.BOOST_ORDER)
            elif key == "pp_fractions":
                features[key] = [0.0] * 4
            elif key.startswith("damage_to_opponent_"):
                features[key] = 0.0
            else:
                features[key] = 0.0
        return features

    # --- Categorical Feature Extraction ---
    species_str = pokemon_data.get("pokemon_form") # Use 'pokemon_form' key
    base_species, forme = utils.split_species_and_form(species_str)
    
    # Determine the generation from the parsed state, default to 9
    gen = parsed_state.get('gen', 9)

    features["pokemon_form_id"] = utils.map_pokemon_form_to_id(base_species, forme, gen=gen)
    features["item_id"] = utils.map_item_to_id(pokemon_data.get("item"))
    
    # Get ability, defaulting if necessary
    provided_ability = pokemon_data.get("ability")
    inferred_ability = utils.get_pokemon_ability(base_species, forme, provided_ability, gen=gen)
    features["ability_id"] = utils.map_ability_to_id(inferred_ability)

    # Infer types from species name if not explicitly provided
    type1_name, type2_name = utils.get_pokemon_types(base_species, forme, gen=gen)
    features["type1_id"] = utils.map_type_to_id(type1_name)
    features["type2_id"] = utils.map_type_to_id(type2_name)
    
    features["status_id"] = utils.map_status_to_id(pokemon_data.get('status'))
    features["gender_id"] = utils.map_gender_to_id(pokemon_data.get('gender', 'N'))  # Default to Neutral
    
    # Move features
    pokemon_moves = pokemon_data.get('moves', [])
    if pokemon_moves:
        # If moves are just a list of strings
        for i, move_name in enumerate(pokemon_moves):
            if i < 4:
                features[f"move{i+1}_id"] = utils.map_move_to_id(move_name)
        # Pad remaining move slots if necessary
        for i in range(len(pokemon_moves), 4):
            features[f"move{i+1}_id"] = settings.PADDING_IDX
    else: # Bench Pokemon have no move data in parsed logs usually
        for i in range(1, 5):
            features[f"move{i}_id"] = settings.PADDING_IDX

    # --- Numerical Feature Extraction ---
    numerical_keys_for_context = settings.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if is_active else settings.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS

    # Initialize all numerical features
    for key in numerical_keys_for_context:
        if key == "stats_normalized":
            features[key] = [0.0] * len(settings.STAT_ORDER)
        elif key == "boosts_normalized":
            features[key] = [0.0] * len(settings.BOOST_ORDER)
        elif key == "pp_fractions":
            features[key] = [0.0] * 4
        else:
            features[key] = 0.0
    
    # HP and Level
    hp = pokemon_data.get('hp', 0)
    max_hp = pokemon_data.get('max_hp', 100)
    features["hp_fraction"] = hp / max_hp if max_hp > 0 else 0.0
    features["level_normalized"] = pokemon_data.get("level", 100) / 100.0

    # Stats (using base stats for now from species name)
    # In a more advanced version, these could be populated from parsed data if available
    base_stats = utils.get_base_stats(base_species, forme, gen=gen)
    base_stats_vector = [base_stats.get(stat, 0) / 255.0 for stat in settings.STAT_ORDER]
    features["stats_normalized"] = base_stats_vector

    # Boosts
    boosts_data = pokemon_data.get("boosts", {})
    boost_vector = []
    for boost_name in settings.BOOST_ORDER:
        boost_val = boosts_data.get(boost_name, 0)
        boost_vector.append((boost_val - settings.MIN_STAT_BOOST) / settings.RANGE_STAT_BOOST)
    features["boosts_normalized"] = boost_vector
    
    # PP fractions
    if is_active and "pp_fractions" in numerical_keys_for_context:
        pp_fractions = []
        current_pp = pokemon_data.get('pp', {})
        for move_name in pokemon_moves:
            max_pp = utils.get_move_pp(move_name, gen)
            remaining_pp = current_pp.get(move_name, max_pp) # Default to max if not tracked yet
            pp_fractions.append(remaining_pp / max(1, max_pp) if max_pp > 0 else 0.0)
        
        # Pad if fewer than 4 moves
        while len(pp_fractions) < 4:
            pp_fractions.append(0.0)
        features["pp_fractions"] = pp_fractions[:4] # Ensure it's exactly 4
        logger.debug(f"Parsed PP fractions for {pokemon_data.get('pokemon_form')}: {features['pp_fractions']}")
    
    # Effect features (simplified - assume no effects for parsed data initially)
    for effect_key in settings.POKEMON_EFFECT_FEATURE_KEYS:
        if effect_key in numerical_keys_for_context:
            features[effect_key] = 0.0
    
    # Add type effectiveness and damage features for active Pokemon
    if is_active:
        features.update(_calculate_type_effectiveness_features(pokemon_data, is_opponent))
        features.update(_calculate_damage_features(pokemon_data, is_opponent))
    
    return features

def _extract_side_features_from_parsed(player_state: Dict[str, Any], opponent_side: bool) -> Dict[str, Any]:
    """
    Extracts side condition features from a parsed state dictionary.
    This version is updated to expect a single `side_conditions` dictionary,
    similar to the structure from a poke-env Battle object.
    """
    features = {}
    prefix = settings.OPPONENT_SIDE_PREFIX if opponent_side else settings.PLAYER_SIDE_PREFIX
    
    # This is the dictionary from the parser, e.g., {'stealthrock': 1, 'reflect': 1}
    side_conditions_dict = player_state.get('side_conditions', {})

    # Iterate through the official map of all possible side conditions
    for sc_enum, proc_info in settings.SIDE_CONDITION_PROCESSING_MAP.items():
        key = prefix + proc_info["key"]
        val = 0.0
        
        # Convert the poke-env enum to a string key (e.g., SideCondition.STEALTH_ROCK -> 'stealthrock')
        condition_str_key = utils.to_id_str(sc_enum.name)
        
        if condition_str_key in side_conditions_dict:
            count = side_conditions_dict[condition_str_key]
            if proc_info["type"] == "binary":
                val = 1.0
            elif proc_info["type"] == "layers":
                val = count / proc_info["max_value"]
            elif proc_info["type"] == "duration":
                val = count / proc_info["max_value"]
        
        features[key] = min(max(val, 0.0), 1.0) # Clip to [0,1]
        
    return features

def _extract_field_weather_features_from_parsed(field_state: Dict[str, Any]) -> Dict[str, Any]:
    """Extracts field and weather features from a parsed state dictionary."""
    features = {}
    
    # Initialize all field/weather features
    for info in settings.FIELD_AND_WEATHER_PROCESSING_MAP.values():
        if "key_presence" in info:
            features[info["key_presence"]] = 0.0
        if info.get("source_enum_type") == "Field" and "key_duration" in info:
            features[info["key_duration"]] = 0.0
    features["current_weather_duration_normalized"] = 0.0
    
    # Map weather/terrain names to IDs
    weather = field_state.get('weather')
    terrain = field_state.get('terrain')
    
    features["active_weather_id"] = utils.map_field_or_weather_to_id(weather)
    features["active_terrain_id"] = utils.map_field_or_weather_to_id(terrain)
    
    # Weather duration
    weather_turns = field_state.get('weather_turns', 0)
    if weather and weather_turns > 0:
        # Try to find the weather in the processing map
        for enum_val, info in settings.FIELD_AND_WEATHER_PROCESSING_MAP.items():
            if hasattr(enum_val, 'name') and weather.lower() in enum_val.name.lower():
                if "key_presence" in info:
                    features[info["key_presence"]] = 1.0
                break
        
        # Normalize duration
        max_duration = settings.MAX_STANDARD_WEATHER_DURATION
        features["current_weather_duration_normalized"] = min(max(weather_turns / max_duration, 0.0), 1.0)
    
    # Similar logic for terrain (if it has duration)
    terrain_turns = field_state.get('terrain_turns', 0)
    if terrain and terrain_turns > 0:
        for enum_val, info in settings.FIELD_AND_WEATHER_PROCESSING_MAP.items():
            if hasattr(enum_val, 'name') and terrain.lower() in enum_val.name.lower():
                if "key_presence" in info:
                    features[info["key_presence"]] = 1.0
                if info.get("source_enum_type") == "Field" and "key_duration" in info:
                    max_duration = info.get("max_value", settings.MAX_FIELD_EFFECT_DURATION)
                    features[info["key_duration"]] = min(max(terrain_turns / max_duration, 0.0), 1.0)
                break
    
    return features

def _extract_request_features_from_parsed(parsed_state: Dict[str, Any]) -> Dict[str, Any]:
    """Extract request features from parsed state (simplified)."""
    features = {}
    request_data = parsed_state.get('request', {})
    
    # Check for team preview state
    is_team_preview = request_data.get('teamPreview', False)
    
    # For parsed replay data, we don't have request info, so use defaults
    # During team preview, no moves are available, only switches.
    features["request_num_available_moves"] = 0.0 if is_team_preview else 1.0
    features["request_num_available_switches"] = 1.0 # Assume all switches available
    features["request_can_mega_evolve"] = 0.0
    features["request_can_z_move"] = 0.0
    features["request_can_dynamax"] = 0.0
    features["request_can_terastallize"] = 0.0
    features["request_tera_type"] = 0.0
    features["request_is_force_switch"] = 1.0 if is_team_preview else 0.0
    
    # Initialize any missing keys from REQUEST_PROCESSING_MAP with default values
    for info in settings.REQUEST_PROCESSING_MAP.values():
        key = info["key"]
        if key not in features:
            features[key] = info.get("default_value", 0.0)
    
    return features

def _calculate_type_effectiveness_features(pokemon_data: Dict[str, Any], is_opponent: bool) -> Dict[str, float]:
    """
    Calculate type effectiveness features for a Pokemon from parsed data.
    
    This adds crucial battle mechanics understanding to our model.
    """
    features = {}
    
    if not pokemon_data:
        return features
    
    # Get Pokemon types
    types = pokemon_data.get('types', [])
    if not types:
        return features
    
    # Calculate offensive type effectiveness (how well this Pokemon's types hit common types)
    # This gives the model understanding of type matchups
    common_types = ['normal', 'fire', 'water', 'electric', 'grass', 'ice', 'fighting', 
                   'poison', 'ground', 'flying', 'psychic', 'bug', 'rock', 'ghost', 
                   'dragon', 'dark', 'steel', 'fairy']
    
    # Offensive effectiveness: How well our STAB moves hit each type
    for target_type in common_types:
        effectiveness_sum = 0.0
        type_count = 0
        
        for poke_type in types:
            if poke_type:
                # Calculate how effective this Pokemon's type is against the target type
                # This is a simplified calculation - in a full implementation we'd use the actual type chart
                effectiveness = _get_type_effectiveness(poke_type, target_type)
                effectiveness_sum += effectiveness
                type_count += 1
        
        if type_count > 0:
            avg_effectiveness = effectiveness_sum / type_count
            features[f"offensive_vs_{target_type}"] = avg_effectiveness
        else:
            features[f"offensive_vs_{target_type}"] = 1.0  # Neutral
    
    # Defensive effectiveness: How well this Pokemon resists each type
    for attacking_type in common_types:
        effectiveness_sum = 0.0
        type_count = 0
        
        for poke_type in types:
            if poke_type:
                # Calculate how effective the attacking type is against this Pokemon's type
                effectiveness = _get_type_effectiveness(attacking_type, poke_type)
                effectiveness_sum += effectiveness
                type_count += 1
        
        if type_count > 0:
            avg_effectiveness = effectiveness_sum / type_count
            features[f"defensive_vs_{attacking_type}"] = avg_effectiveness
        else:
            features[f"defensive_vs_{attacking_type}"] = 1.0  # Neutral
    
    return features

def _calculate_damage_features(pokemon_data: Dict[str, Any], is_opponent: bool) -> Dict[str, float]:
    """
    Calculate damage-related features for a Pokemon from parsed data.
    
    This adds move power and damage calculation understanding.
    """
    features = {}
    
    if not pokemon_data:
        return features
    
    moves = pokemon_data.get('moves', [])
    types = pokemon_data.get('types', [])
    
    # Calculate average move power and coverage
    total_power = 0.0
    stab_moves = 0
    coverage_types = set()
    move_count = 0
    
    for move_name in moves:
        if move_name:
            # Get basic move data (simplified)
            move_power = _get_move_base_power(move_name)
            move_type = _get_move_type(move_name)
            
            if move_power > 0:
                total_power += move_power
                move_count += 1
                
                # Check for STAB
                if move_type in types:
                    stab_moves += 1
                
                # Track coverage
                if move_type:
                    coverage_types.add(move_type)
    
    # Average move power
    features['avg_move_power'] = (total_power / move_count) / 120.0 if move_count > 0 else 0.0  # Normalize by 120 (strong move)
    
    # STAB move ratio
    features['stab_move_ratio'] = stab_moves / max(1, move_count)
    
    # Type coverage (number of different move types)
    features['type_coverage'] = len(coverage_types) / 18.0  # Normalize by total number of types
    
    # Physical vs Special bias (simplified)
    physical_moves = 0
    special_moves = 0
    
    for move_name in moves:
        if move_name:
            category = _get_move_category(move_name)
            if category == 'physical':
                physical_moves += 1
            elif category == 'special':
                special_moves += 1
    
    total_attacking_moves = physical_moves + special_moves
    if total_attacking_moves > 0:
        features['physical_move_ratio'] = physical_moves / total_attacking_moves
        features['special_move_ratio'] = special_moves / total_attacking_moves
    else:
        features['physical_move_ratio'] = 0.0
        features['special_move_ratio'] = 0.0
    
    return features

def _get_type_effectiveness(attacking_type: str, defending_type: str) -> float:
    """
    Simplified type effectiveness calculation.
    
    In a full implementation, this would use the complete type chart.
    For now, we'll implement some key matchups.
    """
    # Simplified type chart - key matchups only
    type_chart = {
        'fire': {'grass': 2.0, 'ice': 2.0, 'bug': 2.0, 'steel': 2.0, 'water': 0.5, 'fire': 0.5, 'rock': 0.5, 'dragon': 0.5},
        'water': {'fire': 2.0, 'ground': 2.0, 'rock': 2.0, 'grass': 0.5, 'water': 0.5, 'dragon': 0.5},
        'electric': {'water': 2.0, 'flying': 2.0, 'electric': 0.5, 'grass': 0.5, 'ground': 0.0, 'dragon': 0.5},
        'grass': {'water': 2.0, 'ground': 2.0, 'rock': 2.0, 'fire': 0.5, 'grass': 0.5, 'poison': 0.5, 'flying': 0.5, 'bug': 0.5, 'dragon': 0.5, 'steel': 0.5},
        'ice': {'grass': 2.0, 'ground': 2.0, 'flying': 2.0, 'dragon': 2.0, 'fire': 0.5, 'water': 0.5, 'ice': 0.5, 'steel': 0.5},
        'fighting': {'normal': 2.0, 'ice': 2.0, 'rock': 2.0, 'dark': 2.0, 'steel': 2.0, 'poison': 0.5, 'flying': 0.5, 'psychic': 0.5, 'bug': 0.5, 'fairy': 0.5, 'ghost': 0.0},
        'poison': {'grass': 2.0, 'fairy': 2.0, 'poison': 0.5, 'ground': 0.5, 'rock': 0.5, 'ghost': 0.5, 'steel': 0.0},
        'ground': {'fire': 2.0, 'electric': 2.0, 'poison': 2.0, 'rock': 2.0, 'steel': 2.0, 'grass': 0.5, 'bug': 0.5, 'flying': 0.0},
        'flying': {'electric': 0.5, 'ice': 0.5, 'rock': 0.5, 'steel': 0.5, 'grass': 2.0, 'fighting': 2.0, 'bug': 2.0},
        'psychic': {'fighting': 2.0, 'poison': 2.0, 'psychic': 0.5, 'steel': 0.5, 'dark': 0.0},
        'bug': {'grass': 2.0, 'psychic': 2.0, 'dark': 2.0, 'fire': 0.5, 'fighting': 0.5, 'poison': 0.5, 'flying': 0.5, 'ghost': 0.5, 'steel': 0.5, 'fairy': 0.5},
        'rock': {'fire': 2.0, 'ice': 2.0, 'flying': 2.0, 'bug': 2.0, 'fighting': 0.5, 'ground': 0.5, 'steel': 0.5},
        'ghost': {'psychic': 2.0, 'ghost': 2.0, 'dark': 0.5, 'normal': 0.0, 'fighting': 0.0},
        'dragon': {'dragon': 2.0, 'steel': 0.5, 'fairy': 0.0},
        'dark': {'fighting': 0.5, 'ghost': 2.0, 'psychic': 2.0, 'dark': 0.5, 'fairy': 0.5},
        'steel': {'ice': 2.0, 'rock': 2.0, 'fairy': 2.0, 'fire': 0.5, 'water': 0.5, 'electric': 0.5, 'steel': 0.5},
        'fairy': {'fire': 0.5, 'fighting': 2.0, 'poison': 0.5, 'dragon': 2.0, 'dark': 2.0, 'steel': 0.5}
    }
    
    if attacking_type in type_chart and defending_type in type_chart[attacking_type]:
        return type_chart[attacking_type][defending_type]
    
    return 1.0  # Neutral effectiveness

def _get_move_base_power(move_name: str) -> float:
    """
    Get base power for a move (simplified).
    
    In a full implementation, this would use the complete move database.
    """
    # Simplified move power database - common moves only
    move_powers = {
        # Physical moves
        'tackle': 40, 'quick-attack': 40, 'scratch': 40,
        'body-slam': 85, 'return': 102, 'double-edge': 120,
        'earthquake': 100, 'stone-edge': 100, 'close-combat': 120,
        'flare-blitz': 120, 'brave-bird': 120, 'wood-hammer': 120,
        'u-turn': 70, 'volt-switch': 70,
        
        # Special moves  
        'ember': 40, 'water-gun': 40, 'thundershock': 40,
        'flamethrower': 90, 'surf': 90, 'thunderbolt': 90,
        'fire-blast': 110, 'hydro-pump': 110, 'thunder': 110,
        'ice-beam': 90, 'blizzard': 110, 'psychic': 90,
        'shadow-ball': 80, 'energy-ball': 90, 'focus-blast': 120,
        
        # Status moves
        'swords-dance': 0, 'nasty-plot': 0, 'calm-mind': 0,
        'stealth-rock': 0, 'spikes': 0, 'toxic-spikes': 0,
        'recover': 0, 'roost': 0, 'rest': 0
    }
    
    normalized_name = move_name.lower().replace(' ', '-')
    return move_powers.get(normalized_name, 80.0)  # Default to moderate power

def _get_move_type(move_name: str) -> str:
    """
    Get type for a move (simplified).
    """
    # Simplified move type database
    move_types = {
        'tackle': 'normal', 'quick-attack': 'normal', 'body-slam': 'normal', 'return': 'normal', 'double-edge': 'normal',
        'ember': 'fire', 'flamethrower': 'fire', 'fire-blast': 'fire', 'flare-blitz': 'fire',
        'water-gun': 'water', 'surf': 'water', 'hydro-pump': 'water',
        'thundershock': 'electric', 'thunderbolt': 'electric', 'thunder': 'electric', 'volt-switch': 'electric',
        'earthquake': 'ground', 'stone-edge': 'rock', 'close-combat': 'fighting',
        'psychic': 'psychic', 'shadow-ball': 'ghost', 'energy-ball': 'grass',
        'ice-beam': 'ice', 'blizzard': 'ice', 'brave-bird': 'flying', 'u-turn': 'bug',
        'focus-blast': 'fighting', 'wood-hammer': 'grass'
    }
    
    normalized_name = move_name.lower().replace(' ', '-')
    return move_types.get(normalized_name, 'normal')

def _get_move_category(move_name: str) -> str:
    """
    Get category for a move (simplified).
    """
    # Simplified move category database
    physical_moves = {
        'tackle', 'quick-attack', 'scratch', 'body-slam', 'return', 'double-edge',
        'earthquake', 'stone-edge', 'close-combat', 'flare-blitz', 'brave-bird', 
        'wood-hammer', 'u-turn'
    }
    
    special_moves = {
        'ember', 'water-gun', 'thundershock', 'flamethrower', 'surf', 'thunderbolt',
        'fire-blast', 'hydro-pump', 'thunder', 'ice-beam', 'blizzard', 'psychic',
        'shadow-ball', 'energy-ball', 'focus-blast', 'volt-switch'
    }
    
    normalized_name = move_name.lower().replace(' ', '-')
    
    if normalized_name in physical_moves:
        return 'physical'
    elif normalized_name in special_moves:
        return 'special'
    else:
        return 'status'