# utils.py
import math
from typing import Dict, Optional # Import Dict and Optional for type hints
from poke_env.data import GenData
from poke_env.environment import Pokemon, Move, MoveCategory, Status, PokemonType, Weather, Field, SideCondition, Battle
from poke_env.data.normalize import to_id_str # Added for species ID normalization

_GEN = 9 # Assuming Gen 8, adjust if needed
_GEN_DATA = GenData.from_gen(_GEN)

# Define STAB bonus (Commonly 1.5, adjust if needed for specific gens/rules)
STAB_BONUS = 1.5

# --- calculate_type_effectiveness function remains the same ---
def calculate_type_effectiveness(move_type: PokemonType | None, opponent_pokemon: Pokemon | None) -> float:
    """Calculates the damage multiplier of a move type against an opponent's types."""
    if not move_type or not opponent_pokemon or not opponent_pokemon.types or not opponent_pokemon.type_1:
         # If opponent types unknown, assume neutral (can happen early battle or with Zoroark)
        return 1.0

    # Using opponent's damage_multiplier method is generally preferred if available
    # as it might incorporate abilities like Levitate implicitly.
    # However, using the type chart directly is also valid if needed.
    # effectiveness = move_type.damage_multiplier(
    #     opponent_pokemon.type_1,
    #     opponent_pokemon.type_2, # Handles None case automatically
    #     type_chart=_GEN_DATA.type_chart,
    # )
    # Let's stick to the target's method for consistency with the damage func:
    effectiveness = opponent_pokemon.damage_multiplier(move_type)
    return effectiveness


def _get_stat_with_boosts(pokemon: Pokemon, stat_name: str, gen_data: GenData) -> float:
    """
    Calculates a Pokemon's stat value including boosts.
    Uses current stat if available, otherwise falls back to base stat from Pokedex.
    """
    current_stat: Optional[int] = pokemon.stats.get(stat_name)
    base_stat_val: Optional[int] = None

    species_id = to_id_str(pokemon.species)
    if species_id in gen_data.pokedex:
        base_stat_val = gen_data.pokedex[species_id]['baseStats'].get(stat_name)
    else:
        # Fallback for species not in pokedex (e.g. "missingno" or if species is an id)
        # Try to see if the species string itself is a key (for older poke-env versions or custom)
        if pokemon.species in gen_data.pokedex:
            base_stat_val = gen_data.pokedex[pokemon.species]['baseStats'].get(stat_name)
        else:
            print(f"Warning: Species '{pokemon.species}' (id: '{species_id}') not found in Pokedex for stat '{stat_name}'. Using default value.")


    # Prioritize current stat if available and valid, otherwise use base stat
    stat_to_use: Optional[float] # Use float for calculations
    if current_stat is not None and current_stat > 0 : # Assuming stats are positive
        stat_to_use = float(current_stat)
    elif base_stat_val is not None and base_stat_val > 0:
        stat_to_use = float(base_stat_val)
        # Crude approximation for level 100 if only base stat is known
        # Real calculation: floor(((2 * B + I + E) * L / 100 + 5) * N)
        # For simplicity here, if we only have base_stat, we assume it's somewhat representative
        # Or, we could scale it by a factor, e.g., base_stat * 2 for a rough level 100 equivalent.
        # Let's assume for now that if pokemon.stats is empty, we are dealing with an early-game
        # representation or a Pokemon whose stats haven't been revealed, so base_stat is the best guess.
    else:
        # Fallback if neither current nor base stat is found (should be rare)
        # print(f"Warning: No valid stat found for {pokemon.species} stat {stat_name}. Defaulting to 90.")
        stat_to_use = 90.0 # Default value if no stat is found

    boost_stage = pokemon.boosts.get(stat_name, 0)
    multiplier = 1.0
    if boost_stage > 0:
        multiplier = (2.0 + boost_stage) / 2.0
    elif boost_stage < 0:
        multiplier = 2.0 / (2.0 - boost_stage)

    return max(1.0, stat_to_use * multiplier) # Ensure stat is at least 1


def estimate_move_damage(move: Move, user: Pokemon, target: Pokemon | None, battle: Battle | None = None) -> float:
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
        return 0.0

    # 2. Get relevant stats and level
    level = getattr(user, 'level', 100)
    base_power = float(move.base_power)

    attack_stat_val: float
    defense_stat_val: float

    if move.category == MoveCategory.PHYSICAL:
        attack_stat_val = _get_stat_with_boosts(user, 'atk', _GEN_DATA)
        defense_stat_val = _get_stat_with_boosts(target, 'def', _GEN_DATA)
    elif move.category == MoveCategory.SPECIAL:
        attack_stat_val = _get_stat_with_boosts(user, 'spa', _GEN_DATA)
        defense_stat_val = _get_stat_with_boosts(target, 'spd', _GEN_DATA)
    else:
        return 0.0

    # Safeguard against division by zero or negative defense
    if defense_stat_val <= 0:
        defense_stat_val = 1

    # 3. Calculate STAB bonus
    stab = STAB_BONUS if move.type and move.type in user.types else 1.0

    # 4. Calculate Type Effectiveness
    effectiveness = target.damage_multiplier(move.type)
    if effectiveness == 0:
        return 0.0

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
        if move.category == MoveCategory.PHYSICAL and SideCondition.REFLECT in battle.side_conditions:
            damage *= 0.5
        elif move.category == MoveCategory.SPECIAL and SideCondition.LIGHT_SCREEN in battle.side_conditions:
            damage *= 0.5

    return max(0.0, damage)

# Example Usage (assuming you have user_pokemon, opponent_pokemon, and a move object):
# estimated_dmg = estimate_move_damage(some_move, user_pokemon, opponent_pokemon)
# print(f"Estimated damage for {some_move.id}: {estimated_dmg:.2f}")
