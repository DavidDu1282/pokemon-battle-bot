# import subprocess
# import json
# import os
import math
from typing import Dict, List, Optional, Tuple
from poke_env.data import GenData
from poke_env.environment import Pokemon, Move, MoveCategory, Status, PokemonType, Weather, Field, SideCondition, Battle
from poke_env.data.normalize import to_id_str

class damage_calculator:
    def __init__(self):

        self._GEN_DATA = []
        for gen in range(1, 10):
            self._GEN_DATA.append(GenData.from_gen(gen))
        self.STAB_BONUS = 1.5

    def get_damage_features(self, battle: Battle, is_player: bool = True) -> Dict[str, float]:
        """
        Calculate damage features for all revealed opponent Pokémon.
        Returns a dictionary with damage values for each revealed opponent Pokémon.
        """
        damage_features = {}
        
        # Get the active Pokémon
        active_pokemon = battle.active_pokemon if is_player else battle.opponent_active_pokemon
        
        # Calculate damage to each revealed opponent Pokémon
        opponent_pokemon = []
        if not is_player:
            if battle.active_pokemon and battle.active_pokemon.species:  # Check if revealed
                opponent_pokemon.append(battle.active_pokemon)
            # Only add team members that have been revealed
            for pokemon in battle.team.values():
                if pokemon and pokemon.species:  # Check if revealed
                    opponent_pokemon.append(pokemon)
        else:
            if battle.opponent_active_pokemon and battle.opponent_active_pokemon.species:  # Check if revealed
                opponent_pokemon.append(battle.opponent_active_pokemon)
            # Only add team members that have been revealed
            for pokemon in battle.opponent_team.values():
                if pokemon and pokemon.species:  # Check if revealed
                    opponent_pokemon.append(pokemon)
        
        for i, defender in enumerate(opponent_pokemon):
            if defender is None:
                continue
            
            for j, move in enumerate(active_pokemon.moves.values()):
                # max_raw, avg_raw, max_percent, avg_percent = self.calculate_damage_to_target(active_pokemon, defender, battle)
                avg_raw, avg_percent = self.estimate_move_damage(move, active_pokemon, defender, battle)

                # Store both raw and percentage values
                # damage_features[f"damage_to_opponent_{i}_max_raw"] = max_raw
                damage_features[f"damage_to_opponent_{i}_with_move_{j}_avg_raw"] = avg_raw
                # damage_features[f"damage_to_opponent_{i}_max_percent"] = max_percent
                damage_features[f"damage_to_opponent_{i}_with_move_{j}_avg_percent"] = avg_percent
        
        return damage_features

    def _get_stat_with_boosts(self, pokemon: Pokemon, stat_name: str, gen_data: GenData) -> float:
        """
        Calculates a Pokemon's stat value including boosts.
        - Uses current stat from pokemon.stats if available (assumed to be post-level/IV/EV/Nature calc).
        - Otherwise, calculates from base stat, level, default IVs/EVs, and neutral Nature.
        - Then applies in-battle stat boosts.
        """
        current_stat_val: Optional[int] = pokemon.stats.get(stat_name)
        if current_stat_val is not None and current_stat_val > 0:
            return current_stat_val
        
        base_stat_val: Optional[int] = None
        stat_value_pre_boost: Optional[float] = None

        species_id = to_id_str(pokemon.species)

        # Attempt to get base stat from Pokedex
        if species_id in gen_data.pokedex:
            base_stat_val = gen_data.pokedex[species_id]['baseStats'].get(stat_name)
        else:
            # Fallback for species not in pokedex (e.g. custom games, "missingno")
            # Try to see if the species string itself is a key
            if pokemon.species in gen_data.pokedex: # Handles cases where pokemon.species might already be an ID
                base_stat_val = gen_data.pokedex[pokemon.species]['baseStats'].get(stat_name)
            else:
                print(f"Warning: Species '{pokemon.species}' (id: '{species_id}') not found in Pokedex for stat '{stat_name}'.")

        # Determine the stat value before applying in-battle boosts
        if base_stat_val is not None and base_stat_val > 0:
            # If current_stat_val is not available, calculate from base_stat_val.
            # This requires pokemon.level.
            if not hasattr(pokemon, 'level') or not isinstance(pokemon.level, int) or pokemon.level <= 0:
                print(f"Warning: Pokemon level for {pokemon.species} is missing or invalid ({getattr(pokemon, 'level', 'N/A')}). Cannot calculate stat from base. Base stat value will be used if possible, or fallback.")
            else:
                level = pokemon.level
                base = float(base_stat_val)
                
                # Default assumptions for IVs, EVs, and Nature when calculating from base
                iv = 31.0  # Assume max IVs
                ev = 0.0   # Assume 0 EVs (floor(EV/4) will be 0)

                if stat_name == "hp":
                    if species_id == "shedinja":
                        stat_value_pre_boost = 1.0
                    else:
                        # Formula: floor(((2 * Base + IV + floor(EV / 4)) * Level / 100) + Level + 10)
                        stat_value_pre_boost = math.floor(
                            ((2 * base + iv + math.floor(ev / 4)) * level / 100) + level + 10
                        )
                else: # For 'atk', 'def', 'spa', 'spd', 'spe'
                    nature_modifier = 1.0  # Assume neutral nature
                    # Formula: floor((floor(((2 * Base + IV + floor(EV / 4)) * Level / 100) + 5)) * Nature)
                    calculated_stat = math.floor(
                        ((2 * base + iv + math.floor(ev / 4)) * level / 100) + 5
                    )
                    stat_value_pre_boost = math.floor(calculated_stat * nature_modifier)
        
        # Fallback if no valid stat could be determined or calculated
        if stat_value_pre_boost is None or stat_value_pre_boost <= 0:
            print(f"Warning: Could not determine a valid pre-boost stat for {pokemon.species} (stat: {stat_name}). Defaulting to a fixed value (e.g., 200).")
            stat_value_pre_boost = 200.0 # Default value if no stat is found or calculated

        # Apply boosts
        boost_stage = pokemon.boosts.get(stat_name, 0)
        multiplier = 1.0
        if boost_stage > 0:
            # Positive boosts: +1 -> 1.5x, +2 -> 2x, ..., +6 -> 4x
            multiplier = (2.0 + boost_stage) / 2.0
        elif boost_stage < 0:
            # Negative boosts: -1 -> 0.66x, -2 -> 0.5x, ..., -6 -> 0.25x
            multiplier = 2.0 / (2.0 - boost_stage)

        final_stat = stat_value_pre_boost * multiplier

        # Ensure stat is at least 1 (e.g. for heavily debuffed stats, or Shedinja's HP)
        return max(1.0, math.floor(final_stat))


    def estimate_move_damage(self, move: Move, user: Pokemon, target: Pokemon | None, battle: Battle | None = None) -> tuple[float, float]:
        """
        Estimates the potential damage of a move based on the core damage formula.
        Now includes field effects like weather, terrain, and screens.

        Args:
            move: The move being considered.
            user: The Pokemon using the move.
            target: The Pokemon receiving the move. Can be None if target is unknown.
            battle: The current battle state. Used for field effects.

        Returns:
            An estimated damage value (float).
        """
        # 1. Handle non-damaging moves or unknown target
        if move.category == MoveCategory.STATUS or move.base_power == 0 or target is None:
            return 0.0, 0.0

        # 2. Get relevant stats and level
        level = getattr(user, 'level', 100)
        base_power = float(move.base_power)

        attack_stat_val: float
        defense_stat_val: float

        if move.category == MoveCategory.PHYSICAL:
            attack_stat_val = self._get_stat_with_boosts(user, 'atk', self._GEN_DATA[battle.gen - 1])
            defense_stat_val = self._get_stat_with_boosts(target, 'def', self._GEN_DATA[battle.gen - 1])
        elif move.category == MoveCategory.SPECIAL:
            attack_stat_val = self._get_stat_with_boosts(user, 'spa', self._GEN_DATA[battle.gen - 1])
            defense_stat_val = self._get_stat_with_boosts(target, 'spd', self._GEN_DATA[battle.gen - 1])
        else:
            return 0.0, 0.0

        # Safeguard against division by zero or negative defense
        if defense_stat_val <= 0:
            defense_stat_val = 1

        # 3. Calculate STAB bonus
        stab = self.STAB_BONUS if move.type and move.type in user.types else 1.0

        # 4. Calculate Type Effectiveness
        effectiveness = target.damage_multiplier(move.type)
        if effectiveness == 0:
            return 0.0, 0.0

        # --- Core Damage Formula Calculation ---
        damage = ((2.0 * level / 5.0) + 2.0)
        damage *= base_power
        damage *= (attack_stat_val / defense_stat_val)
        damage /= 50.0
        damage += 2.0

        # --- Apply Multipliers ---
        # STAB
        damage *= stab

        # Type Effectiveness
        damage *= effectiveness

        # Burn Modifier
        if move.category == MoveCategory.PHYSICAL and user.status == Status.BRN:
            damage *= 0.5

        # Field Effects
        if battle:
            # Weather effects
            if battle.weather:
                weather = next(iter(battle.weather))
                if weather == Weather.SUNNYDAY:
                    if move.type == PokemonType.FIRE:
                        damage *= 1.5
                    elif move.type == PokemonType.WATER:
                        damage *= 0.5
                elif weather == Weather.RAINDANCE:
                    if move.type == PokemonType.WATER:
                        damage *= 1.5
                    elif move.type == PokemonType.FIRE:
                        damage *= 0.5

            # Terrain effects
            for field in battle.fields:
                if field == Field.ELECTRIC_TERRAIN and move.type == PokemonType.ELECTRIC:
                    damage *= 1.3
                elif field == Field.GRASSY_TERRAIN and move.type == PokemonType.GRASS:
                    damage *= 1.3
                elif field == Field.PSYCHIC_TERRAIN and move.type == PokemonType.PSYCHIC:
                    damage *= 1.3
                elif field == Field.MISTY_TERRAIN and move.type == PokemonType.DRAGON:
                    damage *= 0.5

            # Screen effects
            if move.category == MoveCategory.PHYSICAL and SideCondition.REFLECT in battle.opponent_side_conditions:
                damage *= 0.5
            elif move.category == MoveCategory.SPECIAL and SideCondition.LIGHT_SCREEN in battle.opponent_side_conditions:
                damage *= 0.5
            if SideCondition.AURORA_VEIL in battle.opponent_side_conditions:
                damage *= 0.5
                
        raw_dmg = max(0.0, damage)
        pct_dmg = raw_dmg / self._get_stat_with_boosts(target, 'hp', self._GEN_DATA[battle.gen - 1])
        # print(raw_dmg, pct_dmg)
        return raw_dmg, pct_dmg
    
# import logging# At the top of the file, after imports
# logger = logging.getLogger(__name__)

# def _convert_pokemon_to_calc_format(pokemon: Pokemon) -> Dict:
#     """Convert a poke-env Pokemon object to the format expected by the damage calculator."""
#     item = pokemon.item if pokemon.item else "Poke Ball"
#     if item == "unknown_item":
#         item = "Poke Ball"
#     return {
#         "species": pokemon.species,
#         "item": item,
#         "nature": "Serious",  # Default nature if not available
#         "evs": {
#             "hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0
#         },  # Default EVs if not available
#         "ivs": {
#             "hp": 31, "atk": 31, "def": 31, "spa": 31, "spd": 31, "spe": 31
#         },  # Default max IVs
#         "boosts": {stat: pokemon.boosts.get(stat, 0) for stat in ["atk", "def", "spa", "spd", "spe", "accuracy", "evasion"]},
#         "status": pokemon.status.name.lower() if pokemon.status else "",
#         "level": pokemon.level,
#         "ability": pokemon.ability if pokemon.ability else ""
#     }

# def _convert_move_to_calc_format(move: Move) -> Dict:
#     """Convert a poke-env Move object to the format expected by the damage calculator."""
#     return {
#         "name": move.id,
#         "crit": False  # We'll calculate both crit and non-crit damage
#     }

# def _convert_field_to_calc_format(battle: Battle) -> Dict:
#     """Convert battle field conditions to the format expected by the damage calculator."""
#     field_data = {
#         "isGravity": Field.GRAVITY in battle.fields,
#         "weather": next(iter(battle.weather)).name.lower() if battle.weather else None,
#         "terrain": None,
#         "attackerSide": {
#             "isTailwind": False,
#             "isHelpingHand": False
#         },
#         "defenderSide": {
#             "isLightScreen": False,
#             "isReflect": False,
#             "spikes": 0
#         }
#     }
    
#     # Set terrain
#     for field in battle.fields:
#         if field in [Field.ELECTRIC_TERRAIN, Field.GRASSY_TERRAIN, Field.MISTY_TERRAIN, Field.PSYCHIC_TERRAIN]:
#             field_data["terrain"] = field.name.lower().replace("_terrain", "")
#             break
    
#     # Set screens
#     if SideCondition.LIGHT_SCREEN in battle.side_conditions:
#         field_data["defenderSide"]["isLightScreen"] = True
#     if SideCondition.REFLECT in battle.side_conditions:
#         field_data["defenderSide"]["isReflect"] = True
    
#     return field_data


# def run_smogon_calc(gen, attacker_info, defender_info, move_info, field_info=None):
#     """
#     Runs the smogon damage calculator via a Node.js subprocess.
#     Returns both raw damage values and percentage values.
#     """
#     # logger.debug("Running Smogon damage calculator")
#     # logger.debug(f"Input - Gen: {gen}, Move: {move_info.get('name')}")
    
#     calc_input = {
#         "gen": gen,
#         "attacker": attacker_info,
#         "defender": defender_info,
#         "move": move_info,
#         "field": field_info
#     }
#     input_json = json.dumps(calc_input)
#     # logger.debug(f"Calculator input: {input_json}")

#     script_dir = os.path.dirname(__file__)
#     script_path = os.path.join(script_dir, 'js_calculator', 'calculate_damage.js')
#     node_path = 'node'

#     try:
#         process = subprocess.run(
#             [node_path, script_path],
#             input=input_json,
#             capture_output=True,
#             text=True,
#             check=True,
#             encoding='utf-8'
#         )
#         output_json = process.stdout
#         result = json.loads(output_json)
#         # logger.debug(f"Calculator output: {result}")
#         return result

#     except subprocess.CalledProcessError as e:
#         # logger.error(f"Error running damage calculator script: {e.stderr}")
#         return None
#     except json.JSONDecodeError:
#         # logger.error(f"Error decoding JSON output from calculator script: {process.stdout}")
#         return None
#     except FileNotFoundError:
#         # logger.error(f"Error: '{node_path}' or '{script_path}' not found")
#         return None

    # # --- Example Usage (replace with actual data from poke-env) ---
    # gen = 9 # Example: Generation 9

    # # You would need functions to extract this info from poke-env objects
    # attacker_data = {
    #     "species": "Flutter Mane",
    #     "item": "Choice Specs",
    #     "nature": "Timid",
    #     "evs": {"spa": 252, "spe": 252, "spd": 4},
    #     "ivs": {"spa": 31, "spe": 31, "spd": 31, "hp": 31, "atk": 31, "def": 31}, # Assuming max IVs for simplicity
    #     "boosts": {"spa": 0}, # No boosts currently active
    #     "status": "", # No status condition
    #     "level": 100 # Assuming level 100
    #     # Add other relevant fields like ability if necessary for the calc, e.g., "ability": "Protosynthesis"
    # }
    # defender_data = {
    #     "species": "Clodsire",
    #     "item": "Leftovers",
    #     "nature": "Careful",
    #     "evs": {"hp": 252, "spd": 252, "def": 4},
    #     "ivs": {"hp": 31, "spd": 31, "def": 31, "spa": 31, "spe": 31, "atk": 31}, # Assuming max IVs
    #     "boosts": {}, # No boosts
    #     "status": "", # No status
    #     "level": 100
    #     # Add other relevant fields like ability if necessary, e.g., "ability": "Water Absorb"
    # }
    # move_data = {
    #     "name": "Moonblast",
    #     "crit": False # Not a forced critical hit
    #     # Add other relevant move overrides if needed (e.g., power changes)
    # }
    # # Optional: Example field data
    # field_data = {
    #     "isGravity": False,
    #     "weather": None, # e.g., "Sun", "Rain"
    #     "terrain": None, # e.g., "Electric", "Grassy"
    #     "attackerSide": { # Conditions affecting the attacker's side
    #          "isTailwind": False,
    #          "isHelpingHand": False
    #          # ... etc
    #     },
    #     "defenderSide": { # Conditions affecting the defender's side
    #         "isLightScreen": False,
    #         "isReflect": False,
    #         "spikes": 0
    #         # ... etc
    #     }
    # }

    # # Call the function with the prepared data
    # damage_rolls = run_smogon_calc(gen, attacker_data, defender_data, move_data, field_data) # Pass field_data=None if not needed

    # # Process the result
    # if damage_rolls:
    #     print(f"Damage Rolls: {damage_rolls}")
    #     min_damage = min(damage_rolls)
    #     max_damage = max(damage_rolls)
    #     # The official calc often uses percentage calculations as well,
    #     # which you'd need the defender's max HP for.
    #     # defender_max_hp = calculate_hp(...) # You'd need a function for this based on species, level, IVs, EVs
    #     # print(f"Damage Range: {min_damage}-{max_damage} ({min_damage/defender_max_hp*100:.1f}% - {max_damage/defender_max_hp*100:.1f}%)")
    #     print(f"Damage Range (raw): {min_damage}-{max_damage}")

    # else:
    #     print("Damage calculation failed.")
