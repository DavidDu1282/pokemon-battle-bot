# pokemon_ai/agents/rl_player.py
import logging
import numpy as np
import torch
import torch.nn.functional as F
import copy # Import copy for deep copying logits if needed
import sys

from datetime import datetime
from pathlib import Path
from typing import List, Dict, Any # Make sure these imports are at the top
from poke_env.player import Player, BattleOrder, ForfeitBattleOrder
from poke_env.environment.abstract_battle import AbstractBattle
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.move import Move
from poke_env.environment.status import Status
from poke_env.environment.field import Field
from poke_env.environment.side_condition import SideCondition
from gymnasium.spaces import Box, Discrete, Dict

from pokemon_ai.config import settings
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.utils.utils  import safe_get
from pokemon_ai.utils.reward_calculator  import RewardCalculator

class TransformerRLPlayer(Player):
    """
    A Reinforcement Learning agent using a Transformer model to make decisions
    within the poke-env framework.
    Stores turn-by-turn battle data internally to handle concurrent battles safely.
    """
    def __init__(
        self,
        state_processor: GameStateInputProcessor,
        action_model: PokemonActionTransformer,
        device: torch.device = torch.device("cpu"),
        sample_actions: bool = True,
        **kwargs
    ):
        super().__init__(**kwargs)

        root_logger = logging.getLogger()
        if not getattr(root_logger, '_rl_player_root_logging_configured', False):
            root_logger.setLevel(logging.DEBUG) # Root logger can process all levels down to DEBUG

            # --- Assertive: Clear any existing handlers from the root logger ---
            # This ensures that only the handlers defined below are active on the root logger.
            for handler in root_logger.handlers[:]:
                root_logger.removeHandler(handler)
                handler.close() # Important to close handlers to release resources

            LOGS_DIR = Path("logs")
            LOGS_DIR.mkdir(exist_ok=True)

            # --- Root Console Handler (INFO) ---
            console_handler = logging.StreamHandler(sys.stdout) # Explicitly use sys.stdout
            console_handler.setLevel(logging.ERROR) # <<< ONLY INFO and higher for the console
            console_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            console_handler.setFormatter(console_formatter)
            root_logger.addHandler(console_handler)

            # --- Root File Handler (DEBUG) ---
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file_path = LOGS_DIR / f"training_{timestamp}.log"
            file_handler = logging.FileHandler(log_file_path, mode='a')
            file_handler.setLevel(logging.DEBUG) # <<< DEBUG and higher for the file
            file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
            file_handler.setFormatter(file_formatter)
            root_logger.addHandler(file_handler)

            # --- Set levels for other potentially noisy loggers ---
            # logging.getLogger('poke_env').setLevel(logging.INFO) # General poke-env, if needed
            logging.getLogger('websockets').setLevel(logging.WARNING) # Common library used by poke-env

            root_logger.info("Root logging configured. Console: INFO, File: DEBUG.")
            setattr(root_logger, '_rl_player_root_logging_configured', True)
        else:
            root_logger.info("Root logging was already configured by a previous instance.")

        # --- Configure self.logger (the player's specific logger) ---
        # self.logger is initialized by Player's super().__init__()
        if self.logger:
            # Set the player logger's level.
            # poke-env's _configure_logger might set this to INFO by default.
            # Override to DEBUG if you want this player's self.logger.debug() calls to be processed.
            self.logger.setLevel(logging.DEBUG)

            # --- Assertive: Clear any handlers that might have been attached directly to self.logger ---
            # This ensures its messages are exclusively handled by the root logger's handlers.
            # Crucial if poke-env or other code might add handlers to player.logger directly.
            for handler in self.logger.handlers[:]:
                self.logger.removeHandler(handler)
                handler.close()

            # Ensure messages propagate to the root logger. True is the default.
            self.logger.propagate = True

            # Log a test message from self.logger
            # self.logger.info("Player-specific logger (self.logger) configured. Level: DEBUG, Propagate: True, Own Handlers: Cleared.")
            # self.logger.debug("This DEBUG message from self.logger should ONLY appear in the file log.")
        else:
            # This case should ideally not happen if super().__init__ was called correctly
            root_logger.warning("self.logger was not initialized prior to player-specific logging setup.")


        self.state_processor = state_processor.to(device)
        self.action_model = action_model.to(device)
        self.device = device
        self.sample_actions = sample_actions

        # --- Per-Battle Data Storage ---
        # Stores dict[battle_tag, dict{'turns': dict{turn_num: dict{state, logits, indices, etc}}}]
        self.battle_data: Dict[str, Dict[str, Any]] = {}
        # -----------------------------

        # Reward calculator - still needed by the Trainer to process history
        self.reward_calculator = RewardCalculator()

        # Gym spaces (optional)
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(settings.MAX_SEQ_LEN, settings.D_MODEL), dtype=np.float32)
        self.action_space = Dict({
            "base_action": Discrete(settings.NUM_BASE_ACTIONS),
            "mega": Discrete(settings.NUM_GIMMICK_CHOICES),
            "z_move": Discrete(settings.NUM_GIMMICK_CHOICES),
            "dynamax": Discrete(settings.NUM_GIMMICK_CHOICES),
            "tera": Discrete(settings.NUM_GIMMICK_CHOICES)
        })


    # Action Mapping (_map_action_to_battle_order) remains the same as before
    def _map_action_to_battle_order(self, action_indices: dict, battle: AbstractBattle) -> BattleOrder:
        base_action_idx = action_indices['base_action']
        use_mega = action_indices.get('mega', 0) == 1
        use_z = action_indices.get('z_move', 0) == 1
        use_dynamax = action_indices.get('dynamax', 0) == 1
        use_tera = action_indices.get('tera', 0) == 1

        num_gimmicks = sum([use_mega, use_z, use_dynamax])
        if num_gimmicks > 1: use_mega = use_z = use_dynamax = False
        if use_tera and num_gimmicks > 0 and not use_dynamax: use_tera = False

        can_mega = battle.can_mega_evolve
        can_z = battle.can_z_move and battle.active_pokemon and battle.active_pokemon.can_z_move
        can_dynamax = battle.can_dynamax and battle.active_pokemon is not None and not battle.active_pokemon.is_dynamaxed
        can_tera = battle.can_tera

        if use_mega and not can_mega: use_mega = False
        if use_z and not can_z: use_z = False
        if use_dynamax and not can_dynamax: use_dynamax = False
        if use_tera and not can_tera: use_tera = False

        num_available_moves = len(battle.available_moves)
        num_available_switches = len(battle.available_switches)
        order = None

        if not (0 <= base_action_idx < 4 + num_available_switches):
            self.logger.warning(f"Turn {battle.turn}: Invalid base action index {base_action_idx}. Falling back.")
            if battle.available_moves: return self.create_order(battle.available_moves[0])
            elif battle.available_switches: return self.create_order(battle.available_switches[0])
            else: return self.choose_default_move()

        if 0 <= base_action_idx < 4:
            if base_action_idx < num_available_moves:
                move = battle.available_moves[base_action_idx]
                if use_dynamax and move.category == Move.STATUS: move = Move('maxguard', battle=battle)
                order = self.create_order(move, mega=use_mega, z_move=use_z, dynamax=use_dynamax, terastallize=use_tera)
        elif 4 <= base_action_idx < 4 + num_available_switches:
            switch_idx = base_action_idx - 4
            if switch_idx < num_available_switches:
                switch_target = battle.available_switches[switch_idx]
                order = self.create_order(switch_target, terastallize=use_tera)

        if order is None:
            self.logger.warning(f"Turn {battle.turn}: Failed to create valid order for action index {base_action_idx}. Falling back.")
            if battle.available_moves: return self.create_order(battle.available_moves[0])
            elif battle.available_switches: return self.create_order(battle.available_switches[0])
            else: return ForfeitBattleOrder()
        return order

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        """
        Main method called by poke-env to choose an action for the current turn.
        Stores relevant state/action/logits/log_probs in self.battle_data for later processing.
        """
        # 1. Check for edge cases
        if battle.finished:
            self.logger.debug(f"Battle {battle.battle_tag} is finished. No move needed.")
            battle_tag = battle.battle_tag
            if battle_tag in self.battle_data:
                turn = battle.turn
                self.battle_data[battle_tag]['turns'][turn] = {
                    'state_tensor': self.state_processor(battle, device=self.device).cpu(),
                    'action_logits': None,
                    'action_indices': None,
                    'action_log_probs': None,  # Added for finished battles
                    'chosen_order': None,
                    'state_value': self.reward_calculator.calculate_reward(
                        battle,
                        self.battle_data[battle_tag]['last_own_fainted'],
                        self.battle_data[battle_tag]['last_opp_fainted']
                    ),
                    'reward': None,
                    'next_state_tensor': None
                }
            return None # Return None as per superclass documentation for finished battles.

        if battle.force_switch:
            return self.choose_default_move()

        battle_tag = battle.battle_tag
        turn = battle.turn

        if battle_tag not in self.battle_data:
            self.battle_data[battle_tag] = {'turns': {},
                'last_own_fainted': 0,
                'last_opp_fainted': 0
                }
            self.logger.debug(f"Initialized data storage for new battle: {battle_tag}")

        last_own_fainted = self.battle_data[battle_tag]['last_own_fainted']
        last_opp_fainted = self.battle_data[battle_tag]['last_opp_fainted']
        current_state_reward_value = self.reward_calculator.calculate_reward(
            battle,
            last_own_fainted,
            last_opp_fainted
        )
        self.battle_data[battle_tag]['last_own_fainted'] = sum(1 for p in battle.team.values() if p.fainted)
        self.battle_data[battle_tag]['last_opp_fainted'] = sum(1 for p in battle.opponent_team.values() if p.fainted)

        state_tensor = self.state_processor(battle, device=self.device)

        self.action_model.eval()
        with torch.no_grad():
            action_logits = self.action_model(state_tensor)

        num_available_moves = len(battle.available_moves)
        num_available_switches = len(battle.available_switches)
        base_action_mask = torch.zeros(settings.NUM_BASE_ACTIONS, device=self.device)
        base_action_mask[:num_available_moves] = 1.0
        if num_available_switches > 0:
            base_action_mask[4:4 + num_available_switches] = 1.0

        mega_mask = torch.tensor([1.0 if battle.can_mega_evolve else 0.0], device=self.device)
        z_move_mask = torch.tensor([1.0 if battle.can_z_move and battle.active_pokemon and battle.active_pokemon.can_z_move else 0.0], device=self.device)
        dynamax_mask = torch.tensor([1.0 if battle.can_dynamax and battle.active_pokemon and not battle.active_pokemon.is_dynamaxed else 0.0], device=self.device)
        tera_mask = torch.tensor([1.0 if battle.can_tera else 0.0], device=self.device)

        masked_logits = {
            'base_action': action_logits['base_action'].detach() + (1 - base_action_mask) * -1e9,
            'mega': action_logits['mega'].detach() + (1 - mega_mask) * -1e9,
            'z_move': action_logits['z_move'].detach() + (1 - z_move_mask) * -1e9,
            'dynamax': action_logits['dynamax'].detach() + (1 - dynamax_mask) * -1e9,
            'tera': action_logits['tera'].detach() + (1 - tera_mask) * -1e9
        }
        stored_logits = {k: v.cpu() for k, v in masked_logits.items()}

        chosen_indices = {}
        action_log_probs = {} # Initialize dictionary for log probabilities
        for action_type, logits_for_type in masked_logits.items(): # Renamed logits to logits_for_type for clarity
            probs = F.softmax(logits_for_type.squeeze(0), dim=-1)
            current_log_prob = torch.log(torch.tensor(1e-9, device=self.device)).item() # Default log_prob

            if self.sample_actions and torch.sum(probs) > 0:
                try:
                    action_index = torch.multinomial(probs, 1).item()
                except RuntimeError as e:
                    self.logger.warning(f"Multinomial sampling failed for {action_type} (probs: {probs}): {e}. Using argmax.")
                    action_index = torch.argmax(probs, dim=-1).item()
            elif torch.sum(probs) > 0:
                action_index = torch.argmax(probs, dim=-1).item()
            else:
                self.logger.warning(f"No valid action found for {action_type} after masking. Defaulting to index 0.")
                action_index = 0

            chosen_indices[action_type] = action_index

            # Calculate and store log_prob for the chosen action
            if torch.sum(probs) > 0 and 0 <= action_index < len(probs):
                # Ensure probs[action_index] is not zero to avoid -inf log_prob
                # Add a small epsilon for numerical stability if probs[action_index] could be zero
                current_log_prob = torch.log(probs[action_index] + 1e-9).item()
            action_log_probs[action_type] = current_log_prob


        battle_order = self._map_action_to_battle_order(chosen_indices, battle)

        self.battle_data[battle_tag]['turns'][turn] = {
            'state_tensor': state_tensor.cpu(),
            'action_logits': stored_logits,
            'action_indices': chosen_indices,
            'action_log_probs': action_log_probs,  # Store action log probabilities
            'chosen_order': battle_order,
            'state_value': current_state_reward_value,
            'reward': None,
            'next_state_tensor': None
        }
        self.logger.debug(
            f"Turn {battle.turn} ({battle_tag}): Stored state/action. Chosen Order: {battle_order}"
        )

        return battle_order
    # def choose_move(self, battle: AbstractBattle) -> BattleOrder:
    #     """
    #     Main method called by poke-env to choose an action for the current turn.
    #     Stores relevant state/action/logits in self.battle_data for later processing.
    #     """
    #     # 1. Check for edge cases
    #     # REMOVED: self._update_rewards(battle=battle) - Rewards handled by trainer later
    #     if battle.finished:
    #         self.logger.debug(f"Battle {battle.battle_tag} is finished. No move needed.")
    #         # Store final state data before returning
    #         battle_tag = battle.battle_tag
    #         if battle_tag in self.battle_data:
    #             turn = battle.turn
    #             # Store the final state even for finished battles
    #             self.battle_data[battle_tag]['turns'][turn] = {
    #                 'state_tensor': self.state_processor(battle, device=self.device).cpu(),
    #                 'action_logits': None,  # No action needed for finished battle
    #                 'action_indices': None,
    #                 'chosen_order': ForfeitBattleOrder(),
    #                 'state_value': self.reward_calculator.calculate_reward(
    #                     battle,
    #                     self.battle_data[battle_tag]['last_own_fainted'],
    #                     self.battle_data[battle_tag]['last_opp_fainted']
    #                 ),
    #                 'reward': None,
    #                 'next_state_tensor': None
    #             }
    #         return None
    #     if battle.force_switch:
    #         # TODO: Decide if model should predict forced switches or just use default.
    #         # If model predicts, need to ensure state processing and action mapping handle it.
    #         # Using default for now.
    #         return self.choose_default_move()

    #     battle_tag = battle.battle_tag
    #     turn = battle.turn

    #     # Initialize data storage for this battle if it's the first turn we see
    #     if battle_tag not in self.battle_data:
    #         self.battle_data[battle_tag] = {'turns': {},
    #             'last_own_fainted': 0,  # Initialize fainted count
    #             'last_opp_fainted': 0 # Initialize fainted count
    #             }
    #         self.logger.debug(f"Initialized data storage for new battle: {battle_tag}")

    #     # --- Calculate Reward/Value for the CURRENT state ---
    #     # Use the fainted counts stored for this specific battle
    #     last_own_fainted = self.battle_data[battle_tag]['last_own_fainted']
    #     last_opp_fainted = self.battle_data[battle_tag]['last_opp_fainted']
    #     current_state_reward_value = self.reward_calculator.calculate_reward(
    #         battle,
    #         last_own_fainted,
    #         last_opp_fainted
    #     )
    #     # Update fainted counts for the *next* calculation (relevant if reward calc needs delta)
    #     self.battle_data[battle_tag]['last_own_fainted'] = sum(1 for p in battle.team.values() if p.fainted)
    #     self.battle_data[battle_tag]['last_opp_fainted'] = sum(1 for p in battle.opponent_team.values() if p.fainted)
    #     # --- End Reward Calculation ---

    #     # 2. Process battle state
    #     state_tensor = self.state_processor(battle, device=self.device)

    #     # 3. Get action logits from the Transformer model
    #     self.action_model.eval() # Ensure model is in eval mode for inference
    #     with torch.no_grad():
    #         action_logits = self.action_model(state_tensor)

    #     # 4. Create action masks
    #     num_available_moves = len(battle.available_moves)
    #     num_available_switches = len(battle.available_switches)
    #     base_action_mask = torch.zeros(settings.NUM_BASE_ACTIONS, device=self.device)
    #     base_action_mask[:num_available_moves] = 1.0
    #     if num_available_switches > 0:
    #         base_action_mask[4:4 + num_available_switches] = 1.0

    #     mega_mask = torch.tensor([1.0 if battle.can_mega_evolve else 0.0], device=self.device)
    #     z_move_mask = torch.tensor([1.0 if battle.can_z_move and battle.active_pokemon and battle.active_pokemon.can_z_move else 0.0], device=self.device)
    #     dynamax_mask = torch.tensor([1.0 if battle.can_dynamax and battle.active_pokemon and not battle.active_pokemon.is_dynamaxed else 0.0], device=self.device)
    #     tera_mask = torch.tensor([1.0 if battle.can_tera else 0.0], device=self.device)

    #     # 5. Apply masks to logits
    #     # Use .detach() to prevent gradients from flowing back if not needed here
    #     # Also use deepcopy on the dictionary from the model in case it's reused internally
    #     masked_logits = {
    #         'base_action': action_logits['base_action'].detach() + (1 - base_action_mask) * -1e9,
    #         'mega': action_logits['mega'].detach() + (1 - mega_mask) * -1e9,
    #         'z_move': action_logits['z_move'].detach() + (1 - z_move_mask) * -1e9,
    #         'dynamax': action_logits['dynamax'].detach() + (1 - dynamax_mask) * -1e9,
    #         'tera': action_logits['tera'].detach() + (1 - tera_mask) * -1e9
    #     }
    #     # Store logits on CPU to save GPU memory
    #     stored_logits = {k: v.cpu() for k, v in masked_logits.items()}

    #     # 6. Sample or select action indices
    #     chosen_indices = {}
    #     for action_type, logits in masked_logits.items():
    #         probs = F.softmax(logits.squeeze(0), dim=-1)
    #         if self.sample_actions and torch.sum(probs) > 0: # Ensure probs sum > 0 before sampling
    #             try:
    #                 action_index = torch.multinomial(probs, 1).item()
    #             except RuntimeError as e:
    #                 # Handle cases where probabilities might be NaN or all zero after masking/softmax
    #                 self.logger.warning(f"Multinomial sampling failed for {action_type} (probs: {probs}): {e}. Using argmax.")
    #                 action_index = torch.argmax(probs, dim=-1).item()
    #         elif torch.sum(probs) > 0: # Argmax case
    #             action_index = torch.argmax(probs, dim=-1).item()
    #         else: # No valid actions available after masking
    #             self.logger.warning(f"No valid action found for {action_type} after masking. Defaulting to index 0.")
    #             action_index = 0 # Default to index 0 if all masked out
    #         chosen_indices[action_type] = action_index


    #     # 7. Map chosen indices to a poke-env BattleOrder
    #     battle_order = self._map_action_to_battle_order(chosen_indices, battle)

    #     # --- Store turn data associated with this battle_tag and turn ---
    #     # Note: Reward and next_state will be added later by the Trainer/processing logic
    #     self.battle_data[battle_tag]['turns'][turn] = {
    #         'state_tensor': state_tensor.cpu(), # Store state tensor (on CPU)
    #         'action_logits': stored_logits,    # Store masked logits (on CPU)
    #         'action_indices': chosen_indices,  # Store chosen action indices
    #         'chosen_order': battle_order,       # Store the resulting order
    #         'state_value': current_state_reward_value,
    #         'reward': None,                    # Placeholder for reward (to be filled later)
    #         'next_state_tensor': None          # Placeholder for next state (to be filled later)
    #     }
    #     # ---------------------------------------------------------------
    #     self.logger.debug(
    #         f"Turn {battle.turn} ({battle_tag}): Stored state/action. Chosen Order: {battle_order}"
    #     )

    #     return battle_order


    def reset(self):
        """Resets internal RL state variables and clears battle data."""
        self.battle_data.clear() # Clear stored battle data
        self.reset_battles() # Resets poke-env's internal battle tracking
        self.logger.debug("TransformerRLPlayer state reset.")

    # save_model, load_model, set_train_mode remain the same
    def save_model(self, path: str):
        if self.action_model:
            try:
                torch.save(self.action_model.state_dict(), path)
                self.logger.info(f"Action model saved successfully to {path}")
            except Exception as e:
                self.logger.error(f"Error saving action model to {path}: {e}")
        else:
            self.logger.warning("Attempted to save model, but action_model is None.")

    def load_model(self, path: str):
        if self.action_model:
            try:
                self.action_model.load_state_dict(torch.load(path, map_location=self.device))
                self.action_model.to(self.device)
                self.action_model.eval()
                self.logger.info(f"Action model loaded successfully from {path} and set to eval mode.")
            except FileNotFoundError:
                self.logger.error(f"Error loading model: File not found at {path}")
            except Exception as e:
                self.logger.error(f"Error loading action model from {path}: {e}")
        else:
            self.logger.warning("Attempted to load model, but action_model is None.")

    def set_train_mode(self, training: bool = True):
        if self.action_model:
            if training: self.action_model.train()
            else: self.action_model.eval()
            self.logger.debug(f"Action model set to {'training' if training else 'evaluation'} mode.")
        else:
            self.logger.warning("Attempted to set train mode, but action_model is None.")

    # Override stop_listening to include clearing battle_data
    async def stop_listening(self):
        """Stops listening for battle messages and cleans up resources."""
        try:
            # Existing cleanup from superclass or previous implementation
            if hasattr(self, '_ws') and self._ws and not self._ws.closed:
                await self._ws.close()

            self.battles.clear() # Clear poke-env's battle dict
            self.battle_data.clear() # Clear our custom data storage
            # No need to call self.reset() here as we are stopping

            self.logger.info("Successfully stopped listening and cleaned up resources")
        except Exception as e:
            self.logger.error(f"Error during stop_listening: {e}")
            # Attempt cleanup anyway
            self.battles.clear()
            self.battle_data.clear()


# --- End of TransformerRLPlayer class ---

# Example Usage (__main__ block) remains the same for conceptual demonstration
# Note that the get_last_state_action_reward call in the example will now fail
if __name__ == '__main__':

    print("Setting up conceptual example...")
    # ... (setup code remains the same) ...
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_processor = GameStateInputProcessor(d_model=settings.D_MODEL, max_seq_len=settings.MAX_SEQ_LEN).to(device)
    action_model = PokemonActionTransformer(
        d_model=settings.D_MODEL, nhead=8, num_encoder_layers=6,
        dim_feedforward=2048, max_seq_len=settings.MAX_SEQ_LEN, num_base_actions=settings.NUM_BASE_ACTIONS,
        num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=0.1
    ).to(device)
    rl_player = TransformerRLPlayer(
        state_processor=state_processor, action_model=action_model, device=device,
        sample_actions=True, battle_format="gen9randombattle"
    )

    # --- Mock Battle Object (remains the same) ---
    class MockPokemon:
        def __init__(self, species, level, hp_frac, status=None, item=None, ability=None, moves=None, types=None, stats=None, boosts=None, terastallized=False, tera_type=None, effects=None):
            self.species = species; self.level = level; self._current_hp_fraction = hp_frac; self.status = status; self.item = item; self.ability = ability; self.moves = {m: Move(m, battle=None) for m in (moves or [])}; self.types = tuple(types) if types else ('normal', None); self.stats = stats or {'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100}; self.boosts = boosts or {'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0, 'accuracy': 0, 'evasion': 0}; self.terastallized = terastallized; self.tera_type = tera_type if terastallized else None; self.effects = effects or []; self.is_dynamaxed = False; self.maybe_trapped = False; self.trapped = False; self.can_z_move = False; self.available_z_moves = []
        @property
        def current_hp_fraction(self): return self._current_hp_fraction
    class MockBattle(AbstractBattle):
        def __init__(self):
            self._turn = 5; self._player_role = "p1"; self._player_username = "MyRLPlayer"; self._opponent_username = "Opponent"
            self.active_pokemon = MockPokemon("pikachu", 80, 0.8, status=Status.PSN, item="lightball", ability="static", moves=["thunderbolt", "quickattack", "irontail", "volttackle"], types=["electric"])
            self.team = {"p1a": self.active_pokemon, "p1b": MockPokemon("charizard", 85, 1.0), "p1c": MockPokemon("snorlax", 88, 0.3, status=Status.SLP)}
            while len(self.team) < settings.MAX_TEAM_SIZE: self.team[f"p1_{len(self.team)+1}"] = MockPokemon("missingno", 0, 0.0)
            self.opponent_active_pokemon = MockPokemon("gengar", 82, 0.6); self.opponent_team = {"p2a": self.opponent_active_pokemon, "p2b": MockPokemon("machamp", 84, 1.0)}; self.opponent_team_size = 6
            self.side_conditions = {SideCondition.STEALTH_ROCK: 1}; self.opponent_side_conditions = {SideCondition.SPIKES: 2}; self.fields = {Field.ELECTRIC_TERRAIN}; self.weather = None
            self.available_moves = list(self.active_pokemon.moves.values()); self.available_switches = [p for p in self.team.values() if p != self.active_pokemon and p.current_hp_fraction > 0 and p.species != 'missingno']; self.can_mega_evolve = False; self.can_z_move = False; self.can_dynamax = True; self.can_tera = True; self.force_switch = False; self.wait = None; self._finished = False
        @property
        def finished(self) -> bool: return self._finished
        @property
        def lost(self) -> bool | None: return None
        @property
        def won(self) -> bool | None: return None
        @property
        def turn(self) -> int: return self._turn
    mock_battle = MockBattle()
    # --- End Mock Battle ---

    print("\nCalling choose_move...")
    rl_player.reset()
    chosen_order = rl_player.choose_move(mock_battle)
    print(f"Chosen Order: {chosen_order}")

    # Accessing stored data (for demonstration)
    battle_tag = mock_battle.battle_tag # Mock doesn't have a real ID, use a placeholder
    mock_battle_tag = "mockbattle-1"
    # Manually insert data as choose_move doesn't use a real battle ID here
    if mock_battle_tag in rl_player.battle_data and mock_battle.turn in rl_player.battle_data[mock_battle_tag]['turns']:
         turn_data = rl_player.battle_data[mock_battle_tag]['turns'][mock_battle.turn]
         print("\nStored Turn Data (Conceptual):")
         print(f"  State Tensor Shape: {turn_data['state_tensor'].shape}")
         print(f"  Action Logits Keys: {list(turn_data['action_logits'].keys())}")
         print(f"  Action Indices: {turn_data['action_indices']}")
         print(f"  Chosen Order: {turn_data['chosen_order']}")
    else:
         # Since the mock battle doesn't have a real ID handled by poke-env,
         # the data won't be stored under a retrievable key in this example run.
         # We'll simulate the expected structure conceptually.
         print("\nStored Turn Data (Conceptual Structure):")
         print(f"  State Tensor Shape: (1, {settings.MAX_SEQ_LEN}, {settings.D_MODEL})") # Example shape
         print(f"  Action Logits Keys: ['base_action', 'mega', 'z_move', 'dynamax', 'tera']")
         print(f"  Action Indices: {{'base_action': ..., 'mega': ..., ...}}")
         print(f"  Chosen Order: {chosen_order}")


    # --- Saving/Loading (remains the same) ---
    model_save_path = "./transformer_rl_player_test_model.pth"
    print(f"\nSaving model to {model_save_path}...")
    rl_player.save_model(model_save_path)
    print(f"Loading model from {model_save_path}...")
    new_action_model = PokemonActionTransformer(
        d_model=settings.D_MODEL, nhead=8, num_encoder_layers=6,
        dim_feedforward=2048, max_seq_len=settings.MAX_SEQ_LEN, num_base_actions=settings.NUM_BASE_ACTIONS,
        num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=0.1
    ).to(device)
    new_player = TransformerRLPlayer(state_processor, new_action_model, device)
    new_player.load_model(model_save_path)
    import os
    try: os.remove(model_save_path)
    except OSError: pass
    # --- End Saving/Loading ---

    print("\nConceptual example finished.")
