import logging
from poke_env.environment.battle import AbstractBattle
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.status import Status
from poke_env.environment.side_condition import SideCondition
from poke_env.environment.field import Field

from typing import Iterable

from .config import (
    MAX_TEAM_SIZE
)
# Configure logger for the reward calculator
reward_logger = logging.getLogger("RewardCalculator")
# Set default logging level if not configured elsewhere
if not reward_logger.hasHandlers():
    logging.basicConfig(level=logging.INFO) # Or DEBUG for more detail
    reward_logger.setLevel(logging.INFO)

class RewardCalculator:
    """
    Calculates rewards based on the state transition in a Pokemon battle.

    Encapsulates the logic for determining how 'good' a turn was based on
    changes in HP, status, faints, and win/loss conditions.
    """
    def __init__(
        self,
        hp_factor: float = 0.7,        # Weight for HP difference
        status_factor: float = 0.4,
        faint_factor: float = 0.3,
        victory_reward: float = 10.0,
        hazard_factor: float = 0.5,
        boost_factor: float = 0.15,
        penalty_per_turn_factor: float = -0.001
    ):
        """
        Initializes the RewardCalculator with weighting factors.

        Args:
            hp_factor: Multiplier for the normalized HP difference reward.
            status_factor: Multiplier for status condition rewards/penalties.
            faint_factor: Multiplier for fainting rewards/penalties.
            victory_reward: Flat reward added upon winning the battle.
        """
        self.hp_factor = hp_factor
        self.status_factor = status_factor
        self.faint_factor = faint_factor
        self.victory_reward = victory_reward
        self.hazard_factor = hazard_factor
        self.boost_factor = boost_factor
        self.penalty_per_turn_factor = penalty_per_turn_factor
        
        self.logger = logging.getLogger(__name__ + "_reward")

        # Define severity for status conditions (adjust as needed)
        self.STATUS_SEVERITY = {
            Status.BRN: 0.0625,  # Standard burn damage
            Status.PSN: 0.125,   # Standard poison damage
            Status.TOX: 0.0625,  # Toxic starts at 1/16
            Status.PAR: 0.0,     # No direct HP damage, but impacts turns
            Status.SLP: 0.0,     # No direct HP damage, but impacts turns
            Status.FRZ: 0.0,     # No direct HP damage, but impacts turns
            # Include other volatile statuses if desired (e.g., confusion, flinch)
        }

        self.HAZARD_SEVERITY = {
            # Hazard Name: Severity (Fractional HP Impact)
            "stealth_rock": 0.125,     # Neutral damage (1/8). Actual damage varies (1/32 to 1/2).
            "spikes_1": 0.125,        # 1 layer Spikes damage (1/8) for grounded mons.
            "spikes_2": 1/6,          # 2 layers Spikes damage (~0.1667) for grounded mons.
            "spikes_3": 0.25,         # 3 layers Spikes damage (1/4) for grounded mons.
            "toxic_spikes_1": 0.125,   # Causes PSN (initial 1/8 damage/turn) for grounded mons. *Indirect* severity.
            "toxic_spikes_2": 0.0625,  # Causes TOX (initial 1/16 damage/turn) for grounded mons. *Indirect* severity.
            "sticky_web": 0.6,        # Lowers Speed, extremely high value
            # Define severity for non-existence/absence
            "none": 0.0               # Useful for representing the absence of a hazard layer
        }
        reward_logger.info(f"RewardCalculator initialized with factors: HP={hp_factor}, Status={status_factor}, Faint={faint_factor}, Win={victory_reward}, Lose={-victory_reward}")

    def _calculate_hp_reward(self, battle: AbstractBattle) -> float:
        """Calculates reward based on HP difference."""
        own_hp = self._get_team_hp_fraction(battle.team.values(), battle.team_size())
        opp_hp = self._get_team_hp_fraction(battle.opponent_team.values(), battle.team_size())

        hp_reward = (own_hp - opp_hp) * self.hp_factor
        # reward_logger.debug(f"  HP Reward: Own HP Frac={own_hp:.3f}, Opp HP Frac={opp_hp:.3f} -> Reward={hp_reward:.4f}")
        return hp_reward

    def _get_team_hp_fraction(self, team: Iterable[Pokemon], expected_team_size: int = 6) -> float:
        """Calculates the average HP percentage across all expected team slots.

        This method iterates through the known Pokémon on the team, calculates
        their individual HP percentages, and sums them. It assumes any
        Pokémon slots up to the `expected_team_size` that are not revealed
        in the `team` iterable are at 100% health.

        The final result is the total percentage sum divided by `expected_team_size`.

        Args:
            team: An iterable (list, dict values, etc.) of known Pokemon objects.
            expected_team_size: The total number of Pokémon slots expected on
                                this team for the current battle format (e.g.,
                                battle.team_size or battle.opponent_team_size).
                                Must be > 0.

        Returns:
            The average HP percentage for the team (float between 0.0 and 1.0).
            Returns 1.0 if expected_team_size is <= 0 (should not happen with valid input).
        """
        # Use the mandatory argument directly
        if expected_team_size <= 0:
            # Log an error/warning as this indicates bad input
            self.logger.error(f"HP calculation: Invalid expected_team_size ({expected_team_size}). Returning 1.0.")
            # Or raise ValueError("expected_team_size must be positive")
            return 1.0

        total_hp_percentage_sum = 0.0
        revealed_pokemon_count = 0

        if team:
            for pokemon in team:
                if isinstance(pokemon, Pokemon) and \
                    pokemon.current_hp is not None and \
                    pokemon.max_hp is not None and \
                    pokemon.max_hp > 0:

                    individual_hp_fraction = pokemon.current_hp / pokemon.max_hp
                    total_hp_percentage_sum += individual_hp_fraction
                    revealed_pokemon_count += 1
                    # self.logger.debug(f"  Processing {pokemon.species}: HP {pokemon.current_hp}/{pokemon.max_hp} ({individual_hp_fraction:.2f}%)")

        # Calculate the number of unrevealed Pokémon slots
        # Ensure revealed count doesn't exceed expected size (can happen with inconsistent data)
        actual_revealed_count = min(revealed_pokemon_count, expected_team_size)
        unrevealed_count = expected_team_size - actual_revealed_count

        # Add contribution from unrevealed Pokémon (assuming 100% HP = 1.0 fraction)
        total_hp_percentage_sum += unrevealed_count * 1.0

        self.logger.debug(
            f"HP calculation: Expected Size={expected_team_size}, "
            f"Revealed={actual_revealed_count}, Unrevealed={unrevealed_count}, "
            f"Total % Sum={total_hp_percentage_sum:.4f}"
        )

        # Calculate the average percentage
        average_hp_percentage = total_hp_percentage_sum / expected_team_size

        # Ensure the result is clamped between 0.0 and 1.0
        final_fraction = max(0.0, min(1.0, average_hp_percentage))

        self.logger.debug(f"  Final Average HP Fraction = {final_fraction:.4f}")
        return final_fraction

    def _calculate_hazard_reward(self, battle: AbstractBattle) -> float:
        """
        Calculates reward based on hazards present on both sides of the field.

        Penalizes hazards on the player's side and rewards hazards
        on the opponent's side. Scales with the number/layers of hazards.
        """
        own_hazard_penalty = 0.0
        opp_hazard_bonus = 0.0

        # Penalty for hazards on own side
        for hazard, count in battle.side_conditions.items():
            # Multiply severity by the count (e.g., layers of Spikes)
            own_hazard_penalty += self.HAZARD_SEVERITY.get(hazard, 0.0) * count

        # Bonus for hazards on opponent's side
        for hazard, count in battle.opponent_side_conditions.items():
            # Multiply severity by the count
            opp_hazard_bonus += self.HAZARD_SEVERITY.get(hazard, 0.0) * count

        hazard_reward = (opp_hazard_bonus - own_hazard_penalty) * self.hazard_factor
        # reward_logger.debug(f" Hazard Reward: Own Penalty={own_hazard_penalty:.3f}, Opp Bonus={opp_hazard_bonus:.3f} -> Reward={hazard_reward:.4f}")
        return hazard_reward

    # --- New Boost Reward Function ---
    def _calculate_boost_reward(self, battle: AbstractBattle) -> float:
        """
        Calculates reward based on stat boosts/drops on active Pokémon.

        Rewards boosts on the player's active Pokémon and penalizes boosts
        on the opponent's active Pokémon (conversely, rewards drops on opponent
        and penalizes drops on player).
        """
        own_boost_total = 0.0
        opp_boost_total = 0.0

        # Calculate total boost stages for own active Pokemon
        if battle.active_pokemon and not battle.active_pokemon.fainted:
            # Summing boost values: +ve for boosts, -ve for drops
            # Ignore ACCURACY and EVASION for simplicity unless specifically desired
            for stat, stage in battle.active_pokemon.boosts.items():
                if stat not in ('acc'): # Optional: Exclude Acc
                    own_boost_total += stage

        # Calculate total boost stages for opponent's active Pokemon
        if battle.opponent_active_pokemon and not battle.opponent_active_pokemon.fainted:
            # Summing boost values: +ve for boosts, -ve for drops
            # Ignore ACCURACY and EVASION for simplicity unless specifically desired
            for stat, stage in battle.opponent_active_pokemon.boosts.items():
                if stat not in ('acc'): # Optional: Exclude Acc
                    opp_boost_total += stage

        # Reward = (Our Boosts - Opponent Boosts)
        # Positive difference means we are more boosted / less dropped than the opponent
        boost_reward = (own_boost_total - opp_boost_total) * self.boost_factor
        # reward_logger.debug(f" Boost Reward: Own Total={own_boost_total}, Opp Total={opp_boost_total} -> Reward={boost_reward:.4f}")
        return boost_reward

    def _calculate_status_reward(self, battle: AbstractBattle) -> float:
        """
        Calculates reward based on status conditions applied to both teams.

        Penalizes statuses on the player's team and rewards statuses
        on the opponent's team. Considers only non-fainted Pokémon.
        For the opponent's team, statuses are typically only known for
        Pokémon that have been revealed during the battle.
        """
        own_status_penalty = 0.0
        opp_status_bonus = 0.0

        # --- Penalty for own team having status ---
        # Iterate through all Pokémon on the player's team
        for pokemon in battle.team.values():
            # Check if the pokemon exists, has a status, and is not fainted
            if pokemon and pokemon.status and pokemon.current_hp_fraction > 0:
                # Add penalty based on status severity
                own_status_penalty += self.STATUS_SEVERITY.get(pokemon.status, 0.0)

        # --- Bonus for opponent team having status ---
        # Iterate through all known Pokémon on the opponent's team
        for pokemon in battle.opponent_team.values():
            # Check if we have info on the pokemon, it has a known status, and is not fainted
            if pokemon and pokemon.status and pokemon.current_hp_fraction > 0:
                # Add bonus based on status severity
                opp_status_bonus += self.STATUS_SEVERITY.get(pokemon.status, 0.0)

        # --- Calculate final reward ---
        # The reward is the difference between opponent bonus and own penalty, scaled by a factor
        status_reward = (opp_status_bonus - own_status_penalty) * self.status_factor

        # Optional logging (uncomment if needed)
        # reward_logger.debug(f" Status Reward: Own Penalty={own_status_penalty:.3f}, Opp Bonus={opp_status_bonus:.3f} -> Reward={status_reward:.4f}")

        return status_reward

    def _calculate_faint_reward(self, battle: AbstractBattle, last_own_fainted: int, last_opponent_fainted: int) -> float:
        """Calculates reward based on newly fainted Pokemon."""
        new_own_fainted_count = sum(1 for p in battle.team.values() if p.fainted)
        new_opponent_fainted_count = sum(1 for p in battle.opponent_team.values() if p.fainted) # Based on known fainted

        own_fainted_this_turn = max(0, new_own_fainted_count - last_own_fainted)
        opponent_fainted_this_turn = max(0, new_opponent_fainted_count - last_opponent_fainted)

        faint_reward = (opponent_fainted_this_turn - own_fainted_this_turn) * self.faint_factor
        # reward_logger.debug(f"  Faint Reward: Own Fainted={own_fainted_this_turn}, Opp Fainted={opponent_fainted_this_turn} -> Reward={faint_reward:.4f}")
        return faint_reward

    def _calculate_win_loss_reward(self, battle: AbstractBattle) -> float:
        """Calculates reward based on winning or losing the battle."""
        if battle.won:
            # reward_logger.debug(f"  Win/Loss Reward: Battle Won -> Reward={self.victory_reward:.4f}")
            return self.victory_reward
        elif battle.lost:
            # reward_logger.debug(f"  Win/Loss Reward: Battle Lost -> Reward={-self.victory_reward:.4f}")
            return -self.victory_reward
        else:
            # reward_logger.debug(f"  Win/Loss Reward: Battle Ongoing -> Reward=0.0")
            return 0.0

    def calculate_reward(self, battle: AbstractBattle, last_own_fainted: int, last_opponent_fainted: int) -> float:
        """
        Calculates the total reward for the current battle state transition.

        Args:
            battle: The current AbstractBattle object.
            last_own_fainted: Number of own Pokemon fainted *before* this turn.
            last_opponent_fainted: Number of opponent Pokemon fainted *before* this turn.

        Returns:
            The calculated reward for the turn.
        """
        if battle.finished:
            # Final reward calculation focuses on win/loss
            final_reward = self._calculate_win_loss_reward(battle)
            reward_logger.debug(f"Turn {battle.turn}: Final Reward Calculation (Finished) = {final_reward:.4f}")
            return final_reward

        # Calculate components for an ongoing battle
        hp_reward = self._calculate_hp_reward(battle)
        status_reward = self._calculate_status_reward(battle)
        faint_reward = self._calculate_faint_reward(battle, last_own_fainted, last_opponent_fainted)
        boost_reward = self._calculate_boost_reward(battle)
        hazard_reward = self._calculate_hazard_reward(battle)

        turn_penalty = battle.turn * self.penalty_per_turn_factor

        total_reward = hp_reward + status_reward + faint_reward + boost_reward + hazard_reward + turn_penalty

        reward_logger.debug(
            f"Turn {battle.turn}: Intermediate Reward Calc - "
            f"HP: {hp_reward:.4f}, Status: {status_reward:.4f}, Faint: {faint_reward:.4f}, "
            f"Boost: {boost_reward:.4f}, Hazard: {hazard_reward:.4f}, TurnPen: {turn_penalty:.4f}"
            f" -> Total: {total_reward:.4f}"
        )

        return total_reward