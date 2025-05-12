# heuristic_bot_v2.py
import logging
import random
from poke_env.player import Player, BattleOrder, DefaultBattleOrder
from poke_env.environment.move_category import MoveCategory
from poke_env.environment.pokemon_type import PokemonType
from poke_env.environment.move import Move
from poke_env.data import GenData
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.battle import Battle
from utils import estimate_move_damage

# --- Constants ---
_GEN = 9 # Assuming Gen 8, adjust if needed
_GEN_DATA = GenData.from_gen(_GEN)
STAB_BONUS = 1.5
LOW_HP_THRESHOLD = 0.40 # Percentage of health considered "low" for recovery/switching
CRITICAL_HP_THRESHOLD = 0.20 # Percentage of health where switching is highly prioritized
STRONG_EFFECTIVENESS = 2.0 # Threshold for considering a move strongly super effective
WEAK_EFFECTIVENESS = 0.5 # Threshold for considering our Pokemon strongly resisted
RECOVERY_MOVE_NAMES = {"recover", "roost", "moonlight", "morningsun", "synthesis", "softboiled", "rest"} # Add more as needed

# --- Helper Functions ---

class HeuristicBotV2(Player):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)

        self.logger.setLevel(logging.ERROR)
        # Add any bot-specific state if needed
        # e.g., self.hazards_on_opponent_side = set()
        # e.g., self.hazards_on_my_side = set()

    def _should_switch(self, battle: Battle) -> bool:
        """Determines if the current Pokemon is in a critical situation and should switch."""
        current_pokemon = battle.active_pokemon
        opponent_pokemon = battle.opponent_active_pokemon

        if not current_pokemon: return False # Should not happen

        # 1. Critically low HP
        if current_pokemon.current_hp_fraction is not None and current_pokemon.current_hp_fraction <= CRITICAL_HP_THRESHOLD:
            # self.logger.debug(f"{current_pokemon.species} at critical HP ({current_pokemon.current_hp_fraction:.2f}), considering switch.")
            return True

        # 2. Terrible matchup (very weak defensively, poor offensively)
        if opponent_pokemon and opponent_pokemon.types:
            my_defense_score = 0
            opponent_offense_score = 0

            opponent_offense_score = 0.0 # Initialize or keep previous value if in a loop
            # Check opponent's first type's effectiveness against current_pokemon
            if opponent_pokemon.type_1:
                eff1 = current_pokemon.damage_multiplier(opponent_pokemon.type_1)
                opponent_offense_score = max(opponent_offense_score, eff1)
            # Check opponent's second type's effectiveness against current_pokemon
            if opponent_pokemon.type_2:
                eff2 = current_pokemon.damage_multiplier(opponent_pokemon.type_2)
                opponent_offense_score = max(opponent_offense_score, eff2)

            # my_defense_score (more accurately, my_offense_score vs opponent): How well my STABs hit opponent
            my_defense_score = 0.0 # Initialize or keep previous value if in a loop
            # Check current_pokemon's first type's effectiveness against opponent_pokemon
            if current_pokemon.type_1:
                eff_p1 = opponent_pokemon.damage_multiplier(current_pokemon.type_1)
                my_defense_score = max(my_defense_score, eff_p1)
            # Check current_pokemon's second type's effectiveness against opponent_pokemon
            if current_pokemon.type_2:
                eff_p2 = opponent_pokemon.damage_multiplier(current_pokemon.type_2)
                my_defense_score = max(my_defense_score, eff_p2)

            # If opponent hits super effectively AND I hit not very effectively/resisted
            if opponent_offense_score >= STRONG_EFFECTIVENESS and my_defense_score <= WEAK_EFFECTIVENESS:
                # self.logger.debug(f"Bad matchup for {current_pokemon.species} vs {opponent_pokemon.species}, considering switch.")
                return True

        # Add other conditions? e.g., trapped, Perish Song counter low?
        return False

    def _find_best_switch(self, battle: Battle) -> Pokemon | None:
        """Finds the best available Pokemon to switch into, considering matchups."""
        opponent_pokemon = battle.opponent_active_pokemon
        best_switch = None
        best_score = -float('inf')

        available_switches = battle.available_switches
        if not available_switches:
            return None

        current_pokemon = battle.active_pokemon # Needed for comparison

        for pokemon in available_switches:
            # Skip fainted or current pokemon
            if not pokemon or pokemon.fainted or pokemon == current_pokemon:
                continue

            score = 0.0 # Use float for scores

            # --- Score Calculation ---

            # Ensure opponent_pokemon exists before calculating matchups
            if opponent_pokemon:

                # 1. Offensive Matchup: How well does this Pokemon threaten the opponent?
                # Max effectiveness of potential STAB moves against the opponent.
                offensive_potential = 0.0
                if pokemon.types: # Check if the potential switch has types
                    for p_type in pokemon.types:
                        if p_type: # Check if the type itself exists
                            # Calculate effectiveness of p_type against opponent_pokemon
                            effectiveness = opponent_pokemon.damage_multiplier(p_type)
                            offensive_potential = max(offensive_potential, effectiveness)

                    # Higher score for better offensive matchup (super effective is good)
                    if offensive_potential > 1.0:
                        score += offensive_potential * 1.5
                    elif offensive_potential == 1.0:
                        score += 0.1 # Slight preference for neutral STAB over resisted
                    elif offensive_potential < 1.0 and offensive_potential > 0: # Check > 0 for immunity case
                        score -= (1.0 / offensive_potential) # Penalize resisted, more penalty for 0.5x than 0.25x
                    elif offensive_potential == 0.0: # Immune
                        score -= 2.0 # Penalize inability to hit with STAB


                # 2. Defensive Matchup: How well does this Pokemon resist the opponent?
                # Estimate opponent's likely STAB effectiveness against the potential switch.
                opponent_max_effectiveness = 0.0 # Max damage multiplier opponent has on us

                # Check opponent type 1 STAB effectiveness against the potential switch 'pokemon'
                if opponent_pokemon.type_1:
                    effectiveness1 = pokemon.damage_multiplier(opponent_pokemon.type_1)
                    opponent_max_effectiveness = max(opponent_max_effectiveness, effectiveness1)

                # Check opponent type 2 STAB effectiveness against the potential switch 'pokemon'
                if opponent_pokemon.type_2:
                    effectiveness2 = pokemon.damage_multiplier(opponent_pokemon.type_2)
                    opponent_max_effectiveness = max(opponent_max_effectiveness, effectiveness2)

                # We want *lower* opponent effectiveness (resistance). Higher score for better resistance.
                # Defensive scoring needs careful tuning - being hit super effectively is often very bad.
                if opponent_max_effectiveness == 0.0: # Immunity is great
                    score += 3.0
                elif opponent_max_effectiveness < 1.0: # Resistance is good
                    # More points for 0.25x than 0.5x resistance
                    score += (1.0 / (opponent_max_effectiveness + 0.01)) # Add small value to avoid division by zero theoretically
                elif opponent_max_effectiveness == 1.0: # Neutral isn't bad
                    score += 0.1 # Slight boost over being weak
                elif opponent_max_effectiveness > 1.0: # Weakness is bad
                    # Penalize heavily, especially 4x weakness
                    score -= opponent_max_effectiveness * 2.0


            # 3. Health: Prefer healthier Pokemon
            score += pokemon.current_hp_fraction * 0.5 # Value health, but less than matchups

            # 4. Status: Avoid switching in badly statused Pokemon unless necessary
            if pokemon.status and str(pokemon.status) not in ["FNT", "UNK"]: # Ignore fainted/unknown status here
                # Consider different penalties based on status? (e.g., Burn/Poison worse than Para/Sleep if physical attacker/fast)
                score -= 1.0 # Moderate penalty for status


            # --- Update Best Switch ---
            # Optional: Log detailed scoring for debugging
            # self.logger.debug(
            #     f"Switch option: {pokemon.species}, Score: {score:.2f} "
            #     f"(Off: {offensive_potential:.2f}, Def vs Opp STAB: {opponent_max_effectiveness:.2f}, "
            #     f"HP: {pokemon.current_hp_fraction:.2f}, Status: {pokemon.status})"
            # )

            if best_switch is None or score > best_score: # Handle initial case where best_switch is None
                best_score = score
                best_switch = pokemon

        # self.logger.debug(f"Best switch determined: {best_switch.species if best_switch else 'None'} with score {best_score:.2f}")
        return best_switch


    def choose_move(self, battle: Battle) -> BattleOrder:
        """Chooses a move using enhanced heuristics."""

        # print("-" * 30)
        # print(f"Current Turn: {battle.turn}")
        # print(f"Battle object: {battle}")

        # # --- The Key Inspection ---
        # current_weather_attribute = battle.weather
        # print(f"battle.weather attribute: {current_weather_attribute}")
        # print(f"Type of battle.weather: {type(current_weather_attribute)}")


        current_pokemon = battle.active_pokemon
        opponent_pokemon = battle.opponent_active_pokemon

        # --- 0. Handle Edge Cases & Forced Actions ---
        if battle.force_switch or not battle.available_moves:
            # Must switch
            best_switch = self._find_best_switch(battle)
            if best_switch:
                # self.logger.info(f"Forced action or no moves: Switching to {best_switch.species}")
                return self.create_order(best_switch)
            else:
                # self.logger.warning("Forced switch/no moves, but no valid switches found! Choosing randomly.")
                return self.choose_random_move(battle) # Last resort

        # --- 1. Defensive Switching ---
        if self._should_switch(battle):
            best_switch = self._find_best_switch(battle)
            if best_switch and best_switch != current_pokemon: # Ensure we found a valid, different Pokemon
                # self.logger.info(f"Critial situation detected: Switching from {current_pokemon.species} to {best_switch.species}")
                return self.create_order(best_switch)
            # else: self.logger.debug("Switch recommended, but no better switch found. Staying in.")

        # --- 2. Recovery Moves ---
        if current_pokemon.current_hp_fraction is not None and current_pokemon.current_hp_fraction <= LOW_HP_THRESHOLD:
            recovery_moves = [m for m in battle.available_moves if m.id in RECOVERY_MOVE_NAMES]
            if recovery_moves:
                 # Check if opponent is likely to KO us anyway (simplistic check: high power super effective move)
                 can_recover_safely = True
                 if opponent_pokemon:
                     # Check if opponent has a very strong move available (estimate based on known moves or types)
                     # This is complex; for now, just recover if low HP and recovery available.
                     pass # Add more complex safety check later if needed

                 if can_recover_safely:
                    # self.logger.info(f"{current_pokemon.species} is low HP, using recovery move: {recovery_moves[0].id}")
                    return self.create_order(recovery_moves[0]) # Usually only one recovery move

        # --- 3. Offensive Move Selection ---
        best_move = None
        best_move_power = -1.0

        # Consider status moves separately? Or score them?
        # For now, prioritize damaging moves after checking recovery/switch.
        status_moves = []
        damaging_moves = []

        for move in battle.available_moves:
            if move.category == MoveCategory.STATUS:
                status_moves.append(move)
            else:
                damaging_moves.append(move)

        # Find best damaging move based on estimated power
        for move in damaging_moves:
            power = estimate_move_damage(move, current_pokemon, opponent_pokemon)
            if power > best_move_power:
                best_move_power = power
                best_move = move

        # --- 4. Status Move Consideration (Simple) ---
        # If no good damaging move, consider status? Or if a particularly good status move exists?
        # Example: Use Stealth Rock if not already up? Use Toxic on bulky walls?
        # This part needs more sophisticated logic based on game state.
        # For V2, we'll stick to prioritizing damage unless it's very weak.

        # --- 5. Decide Action ---
        # If we found a strong damaging move (super effective or high base power with STAB)
        if best_move and best_move_power > 50: # Threshold for a "decent" move power estimate
            # self.logger.info(f"Choosing best damaging move: {best_move.id} (Est. Power: {best_move_power:.1f})")
            return self.create_order(best_move)

        # If no decent damaging move, consider status moves
        if status_moves:
            # Very basic: just pick one randomly for now
            # TODO: Prioritize specific status moves (hazards, setup, debuffs)
            chosen_status_move = random.choice(status_moves)
            # self.logger.info(f"No strong damaging move, choosing status move: {chosen_status_move.id}")
            return self.create_order(chosen_status_move)

        # If only weak damaging moves and no status moves left
        if best_move:
            # self.logger.info(f"Only weak damaging moves left, choosing highest power: {best_move.id} (Est. Power: {best_move_power:.1f})")
            return self.create_order(best_move)

        # --- 6. Final Fallback ---
        # Should be rare if logic above is sound
        # self.logger.warning("No ideal move found, falling back to random action.")
        return self.choose_random_move(battle)
    
    async def stop_listening(self):
        """Stops listening for battle messages and cleans up resources."""
        # Stop the websocket connection
        if hasattr(self, '_ws'):
            await self._ws.close()
        
        # Clear any remaining battles
        self.battles.clear()
        
        # Reset internal state
        # self.reset()

    # Optional: Add teampreview logic if needed for non-random formats
    # def teampreview(self, battle: Battle) -> BattleOrder:
    #     # Implement teampreview logic here
    #     # Could use a simplified version of the switch scoring
    #     return super().teampreview(battle) # Default or random for now
