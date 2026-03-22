# pokemon_ai/config/settings.py
from typing import List
from poke_env.battle.field import Field
from poke_env.battle.side_condition import SideCondition
from poke_env.battle.weather import Weather
from poke_env.battle.effect import Effect
from poke_env.battle.status import Status

import torch

# --- Padding Index ---
# Define the canonical padding index used across the project
PADDING_IDX = 0

# --- Model Hyperparameters ---
N_HEAD = 8
NUM_ENCODER_LAYERS = 6
D_MODEL = 256  # Dimension of transformer embeddings/hidden states
MAX_SEQ_LEN = 64  # Maximum number of tokens in a processed game state sequence

# --- Transformer Model Specific ---
DIM_FEEDFORWARD = 1024  # Dimension of the feedforward network model in nn.TransformerEncoderLayer, often 4*D_MODEL
DROPOUT = 0.1           # Dropout rate

# --- PPO Training Hyperparameters ---
LEARNING_RATE = 3e-4    # Optimizer learning rate
GAMMA = 0.99            # Discount factor for future rewards
GAE_LAMBDA = 0.95       # Lambda parameter for Generalized Advantage Estimation
CLIP_RATIO = 0.2        # Clipping parameter for PPO surrogate objective
VALUE_COEF = 0.5        # Coefficient for the value function loss in the total PPO loss
ENTROPY_COEF = 0.01     # Coefficient for the entropy bonus (encourages exploration)
MAX_GRAD_NORM = 0.5     # Maximum norm for gradient clipping
PPO_EPOCHS = 10         # Number of optimization epochs per policy update

# --- Embedding Dimensions ---
# Adjust these based on vocabulary size and desired complexity
POKEMON_EMBED_DIM = 64
ITEM_EMBED_DIM = 32
ABILITY_EMBED_DIM = 32
MOVE_EMBED_DIM = 48
TYPE_EMBED_DIM = 16
STATUS_EMBED_DIM = 16
FIELD_EMBED_DIM = 24 # For weather, terrain, side conditions embeddings
NUMERICAL_INTERMEDIATE_DIM = 64
GENDER_EMBED_DIM = 4
D_MODEL_SIDE = 24

# --- Action Space Structure ---
NUM_BASE_ACTIONS = 9 # 4 moves + 5 potential switches
NUM_GIMMICK_CHOICES = 2 # Yes/No for Mega/Z/Dynamax etc.

# --- Game Structure ---
MAX_TEAM_SIZE = 6

# --- Token Type Mapping (Input Sequence Structure) ---
# Define how conceptual game elements map to token types for embeddings
TOKEN_TYPE_MAP = {
    "padding": 0,
    "active_p1": 1,
    "active_p2": 2,
    "bench_p1_pkmn_1": 3,
    "bench_p1_pkmn_2": 4,
    "bench_p1_pkmn_3": 5,
    "bench_p1_pkmn_4": 6,
    "bench_p1_pkmn_5": 7,
    "bench_p1_pkmn_6": 8,
    "bench_p2_pkmn_1": 9,
    "bench_p2_pkmn_2": 10,
    "bench_p2_pkmn_3": 11,
    "bench_p2_pkmn_4": 12,
    "bench_p2_pkmn_5": 13,
    "bench_p2_pkmn_6": 14,
    "side_p1": 15,
    "side_p2": 16,
    "field": 17,
    "request": 18,
    "last_move_p1": 19,
    "last_move_p2": 20,
}
NUM_TOKEN_TYPES = len(TOKEN_TYPE_MAP) # Count includes padding if defined above

# --- Stat Boosts (ensure these are present) ---
MIN_STAT_BOOST = -6
MAX_STAT_BOOST = 6
RANGE_STAT_BOOST = MAX_STAT_BOOST - MIN_STAT_BOOST # Optional, for convenience

# --- Max Durations for Normalization ---
# Side Conditions (from your existing code, ensure they are accurate)
MAX_LAYERS_SPIKES = 3
MAX_LAYERS_TOXIC_SPIKES = 2
MAX_DURATION_SCREENS_VEIL = 8  # Reflect, Light Screen, Aurora Veil (usually 5, 8 with Light Clay)
MAX_DURATION_SAFEGUARD_MIST_CHANT = 5 # Safeguard, Mist, Lucky Chant
MAX_DURATION_TAILWIND = 4
MAX_DURATION_GMAX_PLEDGE_RESIDUAL = 4 # e.g. G-Max Wildfire residual damage

# Weather
MAX_STANDARD_WEATHER_DURATION = 8.0 # For Sunny Day, Rain Dance etc. (5 turns, 8 with Damp/Heat Rock)
# Primal weather (HARSHSUNSHINE, HEAVYRAIN) and STRONGWINDS are indefinite while ability holder is active.
# Their duration might be represented as 1.0 if always max, or handled specially.

# Field Effects
MAX_FIELD_EFFECT_DURATION = 8.0 # For terrains, rooms (5 turns, 8 with Terrain Extender)

# --- Feature Key Lists ---
SIDE_CONDITION_PROCESSING_MAP = {
    SideCondition.STEALTH_ROCK: {
        "key": "stealth_rock",
        "type": "binary",
    },
    SideCondition.STICKY_WEB: {
        "key": "sticky_web",
        "type": "binary",
    },
    SideCondition.SPIKES: {
        "key": "spikes_layers",
        "type": "layers",
        "max_value": MAX_LAYERS_SPIKES, # This constant should also be in config
    },
    SideCondition.TOXIC_SPIKES: {
        "key": "toxic_spikes_layers",
        "type": "layers",
        "max_value": MAX_LAYERS_TOXIC_SPIKES,
    },
    SideCondition.G_MAX_STEELSURGE : { # Assuming this is its name in SideCondition enum
        "key": "gmax_steelsurge",
        "type": "binary",
    },
    SideCondition.REFLECT: {
        "key": "reflect_turns",
        "type": "duration",
        "max_value": MAX_DURATION_SCREENS_VEIL,
    },
    SideCondition.LIGHT_SCREEN: {
        "key": "light_screen_turns",
        "type": "duration",
        "max_value": MAX_DURATION_SCREENS_VEIL,
    },
    SideCondition.AURORA_VEIL: {
        "key": "aurora_veil_turns",
        "type": "duration",
        "max_value": MAX_DURATION_SCREENS_VEIL,
    },
    SideCondition.SAFEGUARD: {
        "key": "safeguard_turns",
        "type": "duration",
        "max_value": MAX_DURATION_SAFEGUARD_MIST_CHANT,
    },
    SideCondition.MIST: {
        "key": "mist_turns",
        "type": "duration",
        "max_value": MAX_DURATION_SAFEGUARD_MIST_CHANT,
    },
    SideCondition.LUCKY_CHANT: {
        "key": "lucky_chant_turns",
        "type": "duration",
        "max_value": MAX_DURATION_SAFEGUARD_MIST_CHANT,
    },
    SideCondition.TAILWIND: {
        # Assuming your SIDE_CONDITION_GENERIC_KEYS uses "tailwind_player_turns"
        "key": "tailwind_player_turns",
        "type": "duration",
        "max_value": MAX_DURATION_TAILWIND,
    },
    SideCondition.G_MAX_WILDFIRE: {
        "key": "gmax_wildfire_player_turns",
        "type": "duration",
        "max_value": MAX_DURATION_GMAX_PLEDGE_RESIDUAL,
    },
    SideCondition.G_MAX_VOLCALITH: {
        "key": "gmax_volcalith_player_turns",
        "type": "duration",
        "max_value": MAX_DURATION_GMAX_PLEDGE_RESIDUAL,
    },
    SideCondition.G_MAX_VINE_LASH: {
        "key": "gmax_vinelash_player_turns",
        "type": "duration",
        "max_value": MAX_DURATION_GMAX_PLEDGE_RESIDUAL,
    },
    SideCondition.G_MAX_CANNONADE: {
        "key": "gmax_cannonade_player_turns",
        "type": "duration",
        "max_value": MAX_DURATION_GMAX_PLEDGE_RESIDUAL,
    },
    # --- Add ALL other SideCondition enums you want to track from poke-env ---
    # Example: If there's a SideCondition.FORESIGHT
    # SideCondition.FORESIGHT: {
    #     "key": "foresight_active", # This key must be in SIDE_CONDITION_GENERIC_KEYS
    #     "type": "binary", # If it's just an on/off effect without duration/layers from side_conditions dict
    # },
}

SIDE_CONDITION_KEYS = [
    info["key"] for info in SIDE_CONDITION_PROCESSING_MAP.values()
]

# # Keys for the active Pokémons (expanded for completeness)
# ACTIVE_POKEMON_KEYS = [
#     "hp_fraction",
#     "atk_boost", "def_boost", "spa_boost", "spd_boost", "spe_boost",
#     "accuracy_boost", "evasion_boost",
#     "status_brn", "status_frz", "status_par", "status_psn", "status_slp", "status_tox",
#     "is_confused",
#     # Optional: "is_dynamaxed", "can_dynamax",
#     # Optional: one-hot encoded types, ability, item if vocabulary is manageable
# ]

FIELD_AND_WEATHER_PROCESSING_MAP = {
    # --- Field Effects ---
    Field.ELECTRIC_TERRAIN: {
        "key_presence": "field_electric_terrain_active",
        "key_duration": "field_electric_terrain_duration",
        "type": "terrain",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.GRASSY_TERRAIN: {
        "key_presence": "field_grassy_terrain_active",
        "key_duration": "field_grassy_terrain_duration",
        "type": "terrain",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.MISTY_TERRAIN: {
        "key_presence": "field_misty_terrain_active",
        "key_duration": "field_misty_terrain_duration",
        "type": "terrain",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.PSYCHIC_TERRAIN: {
        "key_presence": "field_psychic_terrain_active",
        "key_duration": "field_psychic_terrain_duration",
        "type": "terrain",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.TRICK_ROOM: {
        "key_presence": "field_trick_room_active",
        "key_duration": "field_trick_room_duration",
        "type": "room",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.MAGIC_ROOM: {
        "key_presence": "field_magic_room_active",
        "key_duration": "field_magic_room_duration",
        "type": "room",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.WONDER_ROOM: {
        "key_presence": "field_wonder_room_active",
        "key_duration": "field_wonder_room_duration",
        "type": "room",
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION,
    },
    Field.GRAVITY: {
        "key_presence": "field_gravity_active",
        "key_duration": "field_gravity_duration",
        "type": "field_effect", # Generic field effect type
        "source_enum_type": "Field",
        "max_value": MAX_FIELD_EFFECT_DURATION, # Or its specific max duration
    },

    # --- Weather Effects ---
    # For weather, 'key_presence' will be used for one-hot encoding.
    # A separate, single 'weather_duration_normalized' key will handle the current weather's duration.
    Weather.SUNNYDAY: {"key_presence": "weather_sunnyday", "type": "weather_condition", "source_enum_type": "Weather"},
    Weather.RAINDANCE: {"key_presence": "weather_raindance", "type": "weather_condition", "source_enum_type": "Weather"},
    Weather.SANDSTORM: {"key_presence": "weather_sandstorm", "type": "weather_condition", "source_enum_type": "Weather"},
    Weather.HAIL: {"key_presence": "weather_hail", "type": "weather_condition", "source_enum_type": "Weather"}, # Gen 8 and before
    Weather.SNOW: {"key_presence": "weather_snow", "type": "weather_condition", "source_enum_type": "Weather"},   # Gen 9+
    Weather.DESOLATELAND: {"key_presence": "weather_desolateland", "type": "weather_condition", "source_enum_type": "Weather"}, # Primal
    Weather.PRIMORDIALSEA: {"key_presence": "weather_primordialsea", "type": "weather_condition", "source_enum_type": "Weather"},     # Primal
    Weather.DELTASTREAM : {"key_presence": "weather_deltastream", "type": "weather_condition", "source_enum_type": "Weather"},   # Delta Stream
    Weather.UNKNOWN: {"key_presence": "weather_unknown", "type": "weather_condition", "source_enum_type": "Weather"}, 
}

FIELD_AND_WEATHER_KEYS = [
    info["key_presence"] for info in FIELD_AND_WEATHER_PROCESSING_MAP.values()
]


# May need to be updated according to the real strings available from battle.request
REQUEST_PROCESSING_MAP = {
    "CAN_MEGA_EVO": {
        "key": "request_can_mega_evolve",
        "source_lambda": lambda rd: float(any(a.get("canMegaEvo", False) for a in rd.get("active", []))),
        "type": "direct_float", # Lambda directly returns float
        "default_value": 0.0,
    },
    "CAN_ULTRA_BURST": { # Example for Ultra Necrozma
        "key": "request_can_ultra_burst",
        "source_lambda": lambda rd: float(any(a.get("canUltraBurst", False) for a in rd.get("active", []))),
        "type": "direct_float",
        "default_value": 0.0,
    },
    "CAN_Z_MOVE": {
        "key": "request_can_z_move",
        "source_lambda": lambda rd: float(any(m.get("canZMove", False) or m.get("canUseZMove", False) for a in rd.get("active", []) for m in a.get("moves", []))),
        "type": "direct_float",
        "default_value": 0.0,
    },
    "CAN_DYNAMAX": {
        "key": "request_can_dynamax",
        "source_path": ["active", 0, "canDynamax"], # Path for primary active Pokemon
        "type": "boolean_to_float",
        "default_value": 0.0,
    },
    "CAN_TERASTALLIZE": {
        "key": "request_can_terastallize",
        "source_path": ["active", 0, "canTerastallize"],
        "type": "boolean_to_float",
        "default_value": 0.0,
    },
    "IS_FORCE_SWITCH": {
        "key": "request_is_force_switch",
        "source_path": ["forceSwitch"],
        "type": "boolean_to_float", # True if list is not empty or bool is True
        "default_value": 0.0,
    },
    "IS_TRAPPED": { # If the request indicates the active Pokemon is trapped
        "key": "request_is_trapped",
        "source_path": ["active", 0, "trapped"],
        "type": "boolean_to_float",
        "default_value": 0.0,
    },
    "NUM_AVAILABLE_MOVES": { # Count of non-disabled, non-zero PP moves for active
        "key": "request_num_available_moves",
        "source_lambda": lambda rd: sum(1 for m in rd.get("active", [{}])[0].get("moves", []) if not m.get("disabled") and m.get("pp", 0) > 0),
        "type": "count_normalized",
        "default_value": 0.0,
        "normalization_factor": 4.0, # Max 4 moves
    },
    "NUM_AVAILABLE_SWITCHES": { # Count of available switches (non-fainted, non-active)
        "key": "request_num_available_switches",
        "source_lambda": lambda rd: sum(1 for p in rd.get("side", {}).get("pokemon", []) if not p.get("active") and not ('fnt' in p.get("condition", "").lower())),
        "type": "count_normalized",
        "default_value": 0.0,
        "normalization_factor": 5.0, # Max 5 bench Pokemon
    },
    # Example: if specific move types are available (more complex, might need detailed parsing)
    # "HAS_PRIORITY_MOVE": {
    #     "key": "request_has_priority_move",
    #     "source_lambda": lambda rd: # logic to check active moves for priority > 0
    #     "type": "boolean_to_float",
    #     "default_value": 0.0,
    # }
}

request_numerical_keys = [
    info["key"] for info in REQUEST_PROCESSING_MAP.values()
]
# Mapping for Status enums to dictionary keys (suffix part)
# (Ensure Status enum names match these uppercased keys)
PRIMARY_STATUS_TO_KEY = {
    Status.BRN: "brn", Status.FNT: "fnt", Status.FRZ: "frz", Status.PAR: "par",
    Status.PSN: "psn", Status.SLP: "slp", Status.TOX: "tox"
}

PRIMARY_STATUS_KEYS = [val for key, val in PRIMARY_STATUS_TO_KEY.items()]

STAT_ORDER = ['hp', 'atk', 'def', 'spa', 'spd', 'spe']
BOOST_ORDER = ['atk', 'def', 'spa', 'spd', 'spe', 'evasion']

# GENDERS should contain the string representation of poke-env gender enums
# e.g., if str(Gender.MALE) is "MALE". to_id_str will be applied to these in fetch_and_map_data.py
GENDERS = [
    "MALE", "FEMALE", "NEUTRAL" # Assuming these are the str() representations from poke-env
]

# --- Raw Enum Names for Fields and Weathers (for pkmn_mapping.json generation) ---
# These should be the .name attribute of the respective poke-env enums
RAW_WEATHER_ENUM_NAMES = [
    Weather.SUNNYDAY.name,
    Weather.RAINDANCE.name,
    Weather.SANDSTORM.name,
    Weather.HAIL.name, # Or Weather.SNOW.name if poke-env updated this
    Weather.DESOLATELAND.name,
    Weather.PRIMORDIALSEA.name,
    Weather.DELTASTREAM.name,
    # Add Weather.UNKNOWN.name if you want an explicit ID for it, otherwise 'none' covers it
]

RAW_FIELD_ENUM_NAMES = [
    Field.ELECTRIC_TERRAIN.name,
    Field.GRASSY_TERRAIN.name,
    Field.MISTY_TERRAIN.name,
    Field.PSYCHIC_TERRAIN.name,
    Field.TRICK_ROOM.name,
    Field.MAGIC_ROOM.name, # If it exists in poke-env Field enums
    Field.WONDER_ROOM.name, # If it exists in poke-env Field enums
    Field.GRAVITY.name,     # If it exists in poke-env Field enums
    # Add others as they exist in poke_env.battle.Field
]

ALL_RAW_FIELDS_AND_WEATHERS = RAW_WEATHER_ENUM_NAMES + RAW_FIELD_ENUM_NAMES
# --- End Raw Enum Names ---


# --- Normalization Constants --- (as before)
MAX_PERISH_SONG_TURNS = 3.0
MAX_ENCORE_TURNS = 3.0
MAX_DISABLE_TURNS = 4.0
MAX_TRAPPING_TURNS = 5.0

# --- Mapping: Effect Enum -> Feature Key (Flags) ---
# Focus on effects representing an active *state* on the Pokemon.
EFFECT_ENUM_TO_FEATURE_KEY_MAP = {
    # --- Control / Disruption ---
    Effect.CONFUSION:    "effect_confused",
    Effect.ATTRACT:      "effect_attracted",
    Effect.TAUNT:        "effect_taunted",
    Effect.TORMENT:      "effect_tormented",
    Effect.DISABLE:      "effect_move_disabled", # Flag if a move is disabled by this effect
    Effect.HEAL_BLOCK:   "effect_heal_blocked",
    Effect.EMBARGO:      "effect_embargoed",
    Effect.YAWN:         "effect_yawn_pending_sleep",
    Effect.LASER_FOCUS:  "effect_laser_focus_active", # Guaranteed crit next turn
    Effect.IMPRISON:     "effect_imprison_active", # Prevents opponent using shared moves
    Effect.THROAT_CHOP:  "effect_throat_chop_active", # Prevents sound moves
    Effect.EERIE_SPELL:  "effect_eerie_spell_active", # PP reduction effect may last? Check mechanics. Flag for now.

    # --- Damage / Recovery / Trapping over Time ---
    Effect.LEECH_SEED:   "effect_leech_seed_active",
    # Perish Song handled below
    Effect.CURSE:        "effect_cursed_damage_over_time",
    Effect.NIGHTMARE:    "effect_nightmare_active",
    Effect.AQUA_RING:    "effect_aqua_ring_active",
    Effect.INGRAIN:      "effect_ingrain_active", # Also implies trapping
    Effect.SALT_CURE:    "effect_salt_cure_active",
    Effect.SYRUP_BOMB:   "effect_syrup_bomb_debuff", # Speed drops over time
    # Partial Trapping (Map all variants to one flag, or handle duration below)
    Effect.BIND:         "effect_partially_trapped",
    Effect.CLAMP:        "effect_partially_trapped",
    Effect.FIRE_SPIN:    "effect_partially_trapped",
    Effect.INFESTATION:  "effect_partially_trapped",
    Effect.MAGMA_STORM:  "effect_partially_trapped",
    Effect.SAND_TOMB:    "effect_partially_trapped",
    Effect.SNAP_TRAP:    "effect_partially_trapped",
    Effect.WHIRLPOOL:    "effect_partially_trapped",
    Effect.WRAP:         "effect_partially_trapped",
    Effect.OCTOLOCK:     "effect_partially_trapped", # Primarily trapping, stat drops are boosts
    Effect.THUNDER_CAGE: "effect_partially_trapped",
    Effect.G_MAX_CENTIFERNO: "effect_partially_trapped", # Gmax trapping
    Effect.G_MAX_SANDBLAST:  "effect_partially_trapped",

    # --- State Changes / Status-like ---
    Effect.SUBSTITUTE:   "effect_substitute_active",
    Effect.GASTRO_ACID:  "effect_ability_suppressed", # Ability nullified
    Effect.MINIMIZE:     "effect_minimize_active",
    Effect.TAR_SHOT:     "effect_tar_shot_debuff", # Fire weakness + speed drop
    Effect.TELEKINESIS:  "effect_telekinesis_active", # Target grounded, cannot miss
    Effect.MAGNET_RISE:  "effect_magnet_rise_active", # Temporary levitation
    Effect.LOCK_ON:      "effect_lock_on_active", # Next move hits guaranteed
    Effect.MIND_READER:  "effect_lock_on_active", # Map to same key as Lock On
    Effect.TYPECHANGE:   "effect_type_changed", # General flag if type changed by external move
    Effect.TYPEADD:      "effect_type_added", # General flag if type added
    Effect.FORESIGHT:    "effect_identified", # Target identified (can hit Ghost/Evasion)
    Effect.MIRACLE_EYE:  "effect_identified",

    # --- Other Key States ---
    Effect.FOCUS_ENERGY: "effect_focus_energy_active", # Crit boost
    Effect.DEFENSE_CURL: "effect_defense_curl_active", # Rollout/Ice Ball power up state
    Effect.UPROAR:       "effect_uproar_active", # Active noise state
    Effect.LOCKED_MOVE:  "effect_locked_into_move", # From Outrage, Thrash, Choice Items etc.
    Effect.MUST_RECHARGE:"effect_must_recharge", # Turn after Hyper Beam etc.
    Effect.DYNAMAX:      "effect_is_dynamaxed", # Flag if currently Dynamaxed (important!)

    # --- Ability-Related *States* (Worth Tracking Explicitly?) ---
    # These represent an active state resulting FROM an ability, potentially useful.
    Effect.FLASH_FIRE:   "effect_flash_fire_boost_active", # Boost currently active?
    Effect.SLOW_START:   "effect_slow_start_active", # Debuff currently active?
    Effect.NEUTRALIZING_GAS: "effect_ability_suppressed", # Use same key as Gastro Acid? Or separate? Let's group.
    # Protosynthesis/Quark Drive - track WHICH stat is boosted
    Effect.PROTOSYNTHESISATK: "effect_protoquark_atk_boosted",
    Effect.PROTOSYNTHESISDEF: "effect_protoquark_def_boosted",
    Effect.PROTOSYNTHESISSPA: "effect_protoquark_spa_boosted",
    Effect.PROTOSYNTHESISSPD: "effect_protoquark_spd_boosted",
    Effect.PROTOSYNTHESISSPE: "effect_protoquark_spe_boosted",
    Effect.QUARKDRIVEATK:     "effect_protoquark_atk_boosted", # Map to same keys
    Effect.QUARKDRIVEDEF:     "effect_protoquark_def_boosted",
    Effect.QUARKDRIVESPA:     "effect_protoquark_spa_boosted",
    Effect.QUARKDRIVESPD:     "effect_protoquark_spd_boosted",
    Effect.QUARKDRIVESPE:     "effect_protoquark_spe_boosted",
    # Consider if other ability *states* are crucial (e.g., Gulp Missile state, Ice Face broken/active?)

    # Items that grant effects (usually handled by item logic, but if listed here maybe track?)
    # Effect.AIR_BALLOON? (missing from list)
    # Effect.RING_TARGET? (missing from list)
}

# --- Mapping for Effects where the Value (e.g., turns) Matters ---
EFFECT_NEEDS_VALUE_PROCESSING = {
    # Perish Song counter (using specific enums from the provided list)
    Effect.PERISH3: {"key": "effect_perish_song_turns_norm", "value": 3.0 / MAX_PERISH_SONG_TURNS},
    Effect.PERISH2: {"key": "effect_perish_song_turns_norm", "value": 2.0 / MAX_PERISH_SONG_TURNS},
    Effect.PERISH1: {"key": "effect_perish_song_turns_norm", "value": 1.0 / MAX_PERISH_SONG_TURNS},
    # PERISH0 implies faint this turn. Could map to 0.0 or a separate flag "effect_perish_fainting". Let's use 0.0 for now.
    Effect.PERISH0: {"key": "effect_perish_song_turns_norm", "value": 0.0},

    # Encore duration (assuming value is turns)
    Effect.ENCORE: {
       "key": "effect_encored_turns_norm",
       "max_value": MAX_ENCORE_TURNS,
       "processing_type": "normalize_duration", # Tells extractor to use value/max_value
    },
    # Disable duration (assuming value is turns)
    Effect.DISABLE: {
       "key": "effect_disabled_turns_norm",
       "max_value": MAX_DISABLE_TURNS,
       "processing_type": "normalize_duration",
    },

    # Stockpile Count
    Effect.STOCKPILE1: {"key": "effect_stockpile_count_norm", "value": 1.0 / 3.0},
    Effect.STOCKPILE2: {"key": "effect_stockpile_count_norm", "value": 2.0 / 3.0},
    Effect.STOCKPILE3: {"key": "effect_stockpile_count_norm", "value": 3.0 / 3.0},
    # If STOCKPILE itself holds the count in value:
    # Effect.STOCKPILE: {"key": "effect_stockpile_count_norm", "max_value": 3.0, "processing_type": "normalize_count"},

}

# --- Generate POKEMON_EFFECT_FEATURE_KEYS (preserving definition order) ---
_ordered_effect_keys = []
_effect_keys_seen = set() # To handle duplicates gracefully (e.g., multiple enums -> same key)

# Iterate through the simple flag map first, preserving its definition order
for effect_key in EFFECT_ENUM_TO_FEATURE_KEY_MAP.values():
    if effect_key not in _effect_keys_seen:
        _ordered_effect_keys.append(effect_key)
        _effect_keys_seen.add(effect_key)

# Iterate through the value processing map, adding any new keys at the end
for value_info in EFFECT_NEEDS_VALUE_PROCESSING.values():
    effect_key = value_info["key"]
    if effect_key not in _effect_keys_seen:
        _ordered_effect_keys.append(effect_key)
        _effect_keys_seen.add(effect_key)

POKEMON_EFFECT_FEATURE_KEYS = _ordered_effect_keys
# DO NOT SORT HERE

# --- Define POKEMON_NUMERICAL_FEATURE_KEYS (preserving explicit + effect order) ---
# Define the base numerical keys explicitly in the desired order
_base_numerical_keys = [
    "hp_fraction",
    "level_normalized",
    "stats_normalized",         # Represents the 6-element vector,
    "boosts_normalized",        # Represents the 6/7-element vector,
    "pp_fractions",             # Represents the 4-element vector (active only),
    # Add other active-specific dynamic numerical flags here if they are not part of 'effects,
    # For example, if 'is_dynamaxed_turns_left' was a direct numerical feature:,
    # "dynamax_turns_left_normalized,
    "damage_to_opponent_0_max",  # Max damage to opponent's active Pokémon,
    "damage_to_opponent_0_avg",  # Average damage to opponent's active Pokémon,
    "damage_to_opponent_1_max",  # Max damage to opponent's first bench Pokémon,
    "damage_to_opponent_1_avg",  # Average damage to opponent's first bench Pokémon,
    "damage_to_opponent_2_max",  # Max damage to opponent's second bench Pokémon,
    "damage_to_opponent_2_avg",  # Average damage to opponent's second bench Pokémon,
    "damage_to_opponent_3_max",  # Max damage to opponent's third bench Pokémon,
    "damage_to_opponent_3_avg",  # Average damage to opponent's third bench Pokémon,
    "damage_to_opponent_4_max",  # Max damage to opponent's fourth bench Pokémon,
    "damage_to_opponent_4_avg",  # Average damage to opponent's fourth bench Pokémon,
    "damage_to_opponent_5_max",  # Max damage to opponent's fifth bench Pokémon,
    "damage_to_opponent_5_avg",  # Average damage to opponent's fifth bench Pokémon
]

# Start with explicitly active-only base keys
_bench_numerical_keys_to_exclude = set() # Initialize as an empty set
# _bench_numerical_keys_to_exclude = {
#     # "pp_fractions", # No longer excluding this for bench, as tests expect it.
# }

# Define effects that ARE relevant/persistent on the bench
persistent_effect_keys_on_bench = {
    # "effect_perish_song_turns_norm", Perish song resets once on the bench
    
    # Add any other effect keys here that are known to persist and be relevant on the bench.
    # For example, if an effect like "effect_ability_suppressed" from Gastro Acid
    # was deemed relevant to track on the bench (though typically it clears on switch),
    # it would be listed here to PREVENT its exclusion from bench features.
    # Most keys with "_active" in their name are strong candidates for exclusion (i.e., NOT listed here).
}

# Add all other POKEMON_EFFECT_FEATURE_KEYS to the exclusion list for bench Pokemon
# These effects are typically only relevant when a Pokemon is active.
if 'POKEMON_EFFECT_FEATURE_KEYS' in locals() or 'POKEMON_EFFECT_FEATURE_KEYS' in globals():
    for effect_key in POKEMON_EFFECT_FEATURE_KEYS:
        if effect_key not in persistent_effect_keys_on_bench:
            _bench_numerical_keys_to_exclude.add(effect_key)
else:
    print("Warning: POKEMON_EFFECT_FEATURE_KEYS not defined when trying to populate _bench_numerical_keys_to_exclude.")


# For fully detailed, active Pokemon
ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS = list(_base_numerical_keys) 
ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS.extend(POKEMON_EFFECT_FEATURE_KEYS)
# Remove duplicates just in case, preserving order
_seen_active = set()
ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS = [x for x in ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS if not (x in _seen_active or _seen_active.add(x))]


# For bench Pokemon (static info + persistent effects)
BENCH_POKEMON_NUMERICAL_FEATURE_KEYS = [
    k for k in _base_numerical_keys if k not in _bench_numerical_keys_to_exclude
]
BENCH_POKEMON_NUMERICAL_FEATURE_KEYS.extend([
    k for k in POKEMON_EFFECT_FEATURE_KEYS if k not in _bench_numerical_keys_to_exclude
])
# Remove duplicates for bench keys
_seen_bench = set()
BENCH_POKEMON_NUMERICAL_FEATURE_KEYS = [x for x in BENCH_POKEMON_NUMERICAL_FEATURE_KEYS if not (x in _seen_bench or _seen_bench.add(x))]


# --- Side Condition Keys with Prefixes ---
# Ensure your feature extraction creates these prefixed keys
PLAYER_SIDE_PREFIX = "p1_"
OPPONENT_SIDE_PREFIX = "p2_"

PLAYER_SIDE_NUMERICAL_KEYS = [f"{PLAYER_SIDE_PREFIX}{key}" for key in SIDE_CONDITION_KEYS]
OPPONENT_SIDE_NUMERICAL_KEYS = [f"{OPPONENT_SIDE_PREFIX}{key}" for key in SIDE_CONDITION_KEYS]


# Optional: Verify uniqueness if there's any chance of overlap (shouldn't be)
_verify_set_active = set()
_duplicates_active = []
for k in ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS:
    if k in _verify_set_active:
        _duplicates_active.append(k)
    _verify_set_active.add(k)
if _duplicates_active:
    raise ValueError(f"Duplicate keys found in ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS: {_duplicates_active}")

_verify_set_bench = set()
_duplicates_bench = []
for k in BENCH_POKEMON_NUMERICAL_FEATURE_KEYS:
    if k in _verify_set_bench:
        _duplicates_bench.append(k)
    _verify_set_bench.add(k)
if _duplicates_bench:
    raise ValueError(f"Duplicate keys found in BENCH_POKEMON_NUMERICAL_FEATURE_KEYS: {_duplicates_bench}")


# --- Define POKEMON_FEATURE_KEYS (Master List, preserving explicit + numerical/effect order) ---
# This master list might still be useful for defining what the feature extractor should aim to produce.
# It should ideally encompass all keys needed for both active and bench.
_id_keys = [
    "species_id", "item_id", "ability_id", "type1_id", "type2_id", "status_id",
    "move1_id", "move2_id", "move3_id", "move4_id", # Only relevant if is_active
]

# Start with ID keys, then append the ordered numerical + effect keys
POKEMON_FEATURE_KEYS = list(_id_keys)  # Make a copy

# Create a set to track added features and avoid duplicates
_added_features = set(_id_keys)

# Helper function to add features while avoiding duplicates
def _add_unique_features(feature_list):
    for key in feature_list:
        if key not in _added_features:
            POKEMON_FEATURE_KEYS.append(key)
            _added_features.add(key)

# Add features in order of priority
_add_unique_features(ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS)
_add_unique_features(BENCH_POKEMON_NUMERICAL_FEATURE_KEYS)

# Optional: Verify uniqueness
_verify_set_master = set()
_duplicates_master = []
for k in POKEMON_FEATURE_KEYS:
    if k in _verify_set_master:
        _duplicates_master.append(k)
    _verify_set_master.add(k)
if _duplicates_master:
    raise ValueError(f"Duplicate keys found in POKEMON_FEATURE_KEYS: {_duplicates_master} {POKEMON_FEATURE_KEYS}")
# DO NOT SORT HERE

# --- Notes ---
# - Values should be pre-processed (e.g., percentages, normalized stages)
# - Binary presence (0.0/1.0) is used for hazards that don't stack layers.
# - Single-turn effects (Mat Block, Quick Guard, Wide Guard, Crafty Shield) are omitted
#   as they might be better handled as transient state or action properties.
# - Pledge effects create 'sea_of_fire', 'swamp', or 'rainbow', lasting 4 turns.

# --- Reward Function Constants ---
# You should TUNE these weights based on experimentation!
REWARD_VICTORY_FACTOR = 3.0
REWARD_HP_FACTOR = 0.7 # Multiplied by % HP damage dealt
REWARD_FAINT_POKEMON_FACTOR = 0.3
REWARD_STATUS_INFLICTED_FACTOR = 0.3 # For applying status to opponent
REWARD_HAZARD_SET_FACTOR = 0.5 # For setting hazards on opponent side
REWARD_PER_TURN_PENALTY = -0.00001 # Small penalty per turn to prevent infinite loops of switching
REWARD_BOOST_FACTOR = 0.15 # Multiplied by stages of boosts
# ----------------------------------
DEVICE = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
