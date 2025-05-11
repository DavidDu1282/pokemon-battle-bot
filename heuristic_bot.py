# heuristic_bot.py
import random # Needed for the final fallback option in choose_random_move if other options fail
import numpy as np # Used in the teampreview example, though not directly in this bot's choose_move
from poke_env.player import Player
from poke_env.environment.move_category import MoveCategory
from poke_env.data.gen_data import GenData # Import GenData
from poke_env.environment.pokemon import Pokemon # Import Pokemon for type hinting
from poke_env.environment.battle import Battle # Import Battle for type hinting

# Define the type effectiveness calculation function similar to the teampreview example
# This helps centralize the type logic if needed elsewhere, though it's simple here.
# Note: Gen 8 data is assumed based on the class initialization.
_GEN = 8
_GEN_DATA = GenData.from_gen(_GEN)

def calculate_type_effectiveness(move_type, opponent_pokemon):
    """Calculates the damage multiplier of a move type against an opponent's types."""
    if opponent_pokemon and opponent_pokemon.types and opponent_pokemon.type_1:
        return move_type.damage_multiplier(
            opponent_pokemon.type_1,
            opponent_pokemon.type_2, # Handles None case automatically
            type_chart=_GEN_DATA.type_chart,
        )
    return 1.0 # Default to neutral if opponent types are unknown

class HeuristicBot(Player):
    def __init__(self, **kwargs):
        """
        Initializes the HeuristicBot.

        Accepts standard Player keyword arguments like:
        - battle_format (str): The format for battles (e.g., "gen8randombattle").
        - log_level (int): Logging level (e.g., 20 for INFO, 25 for essential events).
        - server_configuration (ServerConfiguration): Server connection details.
        - team (str | Teambuilder): Team for non-random formats.
        - avatar (str): Player avatar name.
        - save_replays (bool | str): Whether/where to save replays.
        - max_concurrent_battles (int): Max parallel battles (0 for unlimited).
        - start_timer_on_battle_start (bool): Whether to start the showdown timer.
        """
        super().__init__(**kwargs)
        # GenData is loaded during class definition (_GEN_DATA)
        # and is accessible via the calculate_type_effectiveness function
        # or directly if needed: _GEN_DATA

    def choose_move(self, battle: Battle):
        """
        Chooses a move based on a predefined heuristic:
        1. Best super-effective attacking move.
        2. Any available status move.
        3. Highest base power non-super-effective attacking move.
        4. Random valid action (move or switch).
        """
        opponent_pokemon: Pokemon | None = battle.opponent_active_pokemon

        # Handle cases where opponent isn't revealed or available
        if opponent_pokemon is None:
            # Use default random choice if no opponent info
            return self.choose_random_move(battle)

        # --- 1. Find the best super-effective attacking move ---
        best_super_effective_move = None
        best_multiplier = 1.0 # Start slightly above 1 to ensure only >1 effectiveness is chosen

        available_moves = battle.available_moves
        if not available_moves: # No moves available, must switch
            return self.choose_random_move(battle) # Will choose a switch if possible

        for move in available_moves:
            if move.base_power > 0: # Check if it's an attacking move
                effectiveness = calculate_type_effectiveness(move.type, opponent_pokemon)
                if effectiveness > best_multiplier:
                    best_multiplier = effectiveness
                    best_super_effective_move = move

        if best_super_effective_move:
            # self.logger.debug(f"HeuristicBot: Using super-effective move {best_super_effective_move.id} (x{best_multiplier:.1f})")
            return self.create_order(best_super_effective_move)

        # --- 2. If no super-effective move, look for status moves ---
        status_moves = [
            move for move in available_moves if move.category == MoveCategory.STATUS
        ]
        if status_moves:
            chosen_status_move = random.choice(status_moves)
            # self.logger.debug(f"HeuristicBot: Using status move {chosen_status_move.id}")
            return self.create_order(chosen_status_move)

        # --- 3. If no super-effective or status moves, find highest power attacking move ---
        # Filter out moves already considered (super effective ones) or status moves
        other_attacking_moves = [
            move for move in available_moves
            if move.base_power > 0 and move != best_super_effective_move # Exclude the best super-effective one if found
        ]

        if other_attacking_moves:
            best_other_move = max(other_attacking_moves, key=lambda move: move.base_power)
            # self.logger.debug(f"HeuristicBot: Using highest power move {best_other_move.id} (Power: {best_other_move.base_power})")
            return self.create_order(best_other_move)

        # --- 4. Fallback: If only non-damaging, non-status moves left, or edge cases ---
        # self.logger.debug("HeuristicBot: Falling back to random choice.")
        return self.choose_random_move(battle)

    # The teampreview method from quickstart could be added here if needed
    # for formats where teampreview is relevant (e.g., OU, not Random Battles).
    # Example structure:
    # def teampreview(self, battle):
    #     mon_performance = {}
    #     # ... calculation logic using teampreview_performance function ...
    #     ordered_mons = sorted(mon_performance, key=lambda k: -mon_performance[k])
    #     return "/team " + "".join([str(i + 1) for i in ordered_mons])

# Example teampreview helper function (from quickstart)
# def teampreview_performance(mon_a, mon_b):
#     a_on_b = b_on_a = -np.inf
#     for type_ in mon_a.types:
#         if type_: a_on_b = max(a_on_b, type_.damage_multiplier(*mon_b.types, type_chart=_GEN_DATA.type_chart))
#     for type_ in mon_b.types:
#         if type_: b_on_a = max(b_on_a, type_.damage_multiplier(*mon_a.types, type_chart=_GEN_DATA.type_chart))
#     return a_on_b - b_on_a