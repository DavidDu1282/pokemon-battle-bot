# pokemon_ai/rl_player.py
import logging
import numpy as np
import torch
import torch.nn.functional as F
import copy # Import copy for deep copying logits if needed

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

from . import config
from .input_pipeline import GameStateInputProcessor
from .transformer import PokemonActionTransformer
from .utils import safe_get
from .reward_calculator import RewardCalculator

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

        # --- Logging Setup ---
        LOGS_DIR = Path("logs")
        LOGS_DIR.mkdir(exist_ok=True)
        root_logger = logging.getLogger()
        if not root_logger.handlers:
            # Basic setup if no handlers exist yet
            logging.basicConfig(level=logging.DEBUG, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            log_file_path = LOGS_DIR / f"training_{timestamp}.log"
            file_handler = logging.FileHandler(log_file_path, mode='a')
            file_handler.setLevel(logging.DEBUG)
            formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
            file_handler.setFormatter(formatter)
            root_logger.addHandler(file_handler)
        # --- End Logging Setup ---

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
        self.observation_space = Box(low=-np.inf, high=np.inf, shape=(config.MAX_SEQ_LEN, config.D_MODEL), dtype=np.float32)
        self.action_space = Dict({
            "base_action": Discrete(config.NUM_BASE_ACTIONS),
            "mega": Discrete(config.NUM_GIMMICK_CHOICES),
            "z_move": Discrete(config.NUM_GIMMICK_CHOICES),
            "dynamax": Discrete(config.NUM_GIMMICK_CHOICES),
            "tera": Discrete(config.NUM_GIMMICK_CHOICES)
        })

        # --- REMOVED SHARED STATE ATTRIBUTES ---
        # self._current_battle_state_tensor: torch.Tensor | None = None
        # self._last_action_logits: dict[str, torch.Tensor] | None = None
        # self._last_action_indices: dict[str, int] | None = None
        # self._last_action_battle_order: BattleOrder | None = None
        # self._cumulative_reward: float = 0.0
        # self._current_turn_reward: float = 0.0
        # self._last_own_fainted: int = 0
        # self._last_opponent_fainted: int = 0
        # --- END REMOVED SHARED STATE ATTRIBUTES ---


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
            else: return ForfeitBattleOrder()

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
        Stores relevant state/action/logits in self.battle_data for later processing.
        """
        # 1. Check for edge cases
        # REMOVED: self._update_rewards(battle=battle) - Rewards handled by trainer later
        if battle.finished:
            return ForfeitBattleOrder()
        if battle.force_switch:
            # TODO: Decide if model should predict forced switches or just use default.
            # If model predicts, need to ensure state processing and action mapping handle it.
            # Using default for now.
            return self.choose_default_move()

        battle_tag = battle.battle_tag
        turn = battle.turn

        # Initialize data storage for this battle if it's the first turn we see
        if battle_tag not in self.battle_data:
            self.battle_data[battle_tag] = {
                'turns': {},
                'last_own_fainted': 0,  # Initialize fainted count
                'last_opp_fainted': 0 # Initialize fainted count
                }
            self.logger.debug(f"Initialized data storage for new battle: {battle_tag}")

        # --- Calculate Reward/Value for the CURRENT state ---
        # Use the fainted counts stored for this specific battle
        last_own_fainted = self.battle_data[battle_tag]['last_own_fainted']
        last_opp_fainted = self.battle_data[battle_tag]['last_opp_fainted']
        current_state_reward_value = self.reward_calculator.calculate_reward(
            battle,
            last_own_fainted,
            last_opp_fainted
        )
        # Update fainted counts for the *next* calculation (relevant if reward calc needs delta)
        self.battle_data[battle_tag]['last_own_fainted'] = sum(1 for p in battle.team.values() if p.fainted)
        self.battle_data[battle_tag]['last_opp_fainted'] = sum(1 for p in battle.opponent_team.values() if p.fainted)
        # --- End Reward Calculation ---

        # 2. Process battle state
        state_tensor = self.state_processor(battle, device=self.device)

        # 3. Get action logits from the Transformer model
        self.action_model.eval() # Ensure model is in eval mode for inference
        with torch.no_grad():
            action_logits = self.action_model(state_tensor)

        # 4. Create action masks
        num_available_moves = len(battle.available_moves)
        num_available_switches = len(battle.available_switches)
        base_action_mask = torch.zeros(config.NUM_BASE_ACTIONS, device=self.device)
        base_action_mask[:num_available_moves] = 1.0
        if num_available_switches > 0:
            base_action_mask[4:4 + num_available_switches] = 1.0

        mega_mask = torch.tensor([1.0 if battle.can_mega_evolve else 0.0], device=self.device)
        z_move_mask = torch.tensor([1.0 if battle.can_z_move and battle.active_pokemon and battle.active_pokemon.can_z_move else 0.0], device=self.device)
        dynamax_mask = torch.tensor([1.0 if battle.can_dynamax and battle.active_pokemon and not battle.active_pokemon.is_dynamaxed else 0.0], device=self.device)
        tera_mask = torch.tensor([1.0 if battle.can_tera else 0.0], device=self.device)

        # 5. Apply masks to logits
        # Use .detach() to prevent gradients from flowing back if not needed here
        # Also use deepcopy on the dictionary from the model in case it's reused internally
        masked_logits = {
            'base_action': action_logits['base_action'].detach() + (1 - base_action_mask) * -1e9,
            'mega': action_logits['mega'].detach() + (1 - mega_mask) * -1e9,
            'z_move': action_logits['z_move'].detach() + (1 - z_move_mask) * -1e9,
            'dynamax': action_logits['dynamax'].detach() + (1 - dynamax_mask) * -1e9,
            'tera': action_logits['tera'].detach() + (1 - tera_mask) * -1e9
        }
        # Store logits on CPU to save GPU memory
        stored_logits = {k: v.cpu() for k, v in masked_logits.items()}

        # 6. Sample or select action indices
        chosen_indices = {}
        for action_type, logits in masked_logits.items():
            probs = F.softmax(logits.squeeze(0), dim=-1)
            if self.sample_actions and torch.sum(probs) > 0: # Ensure probs sum > 0 before sampling
                try:
                    action_index = torch.multinomial(probs, 1).item()
                except RuntimeError as e:
                    # Handle cases where probabilities might be NaN or all zero after masking/softmax
                    self.logger.warning(f"Multinomial sampling failed for {action_type} (probs: {probs}): {e}. Using argmax.")
                    action_index = torch.argmax(probs, dim=-1).item()
            elif torch.sum(probs) > 0: # Argmax case
                action_index = torch.argmax(probs, dim=-1).item()
            else: # No valid actions available after masking
                self.logger.warning(f"No valid action found for {action_type} after masking. Defaulting to index 0.")
                action_index = 0 # Default to index 0 if all masked out
            chosen_indices[action_type] = action_index


        # 7. Map chosen indices to a poke-env BattleOrder
        battle_order = self._map_action_to_battle_order(chosen_indices, battle)

        # --- Store turn data associated with this battle_tag and turn ---
        # Note: Reward and next_state will be added later by the Trainer/processing logic
        self.battle_data[battle_tag]['turns'][turn] = {
            'state_tensor': state_tensor.cpu(), # Store state tensor (on CPU)
            'action_logits': stored_logits,    # Store masked logits (on CPU)
            'action_indices': chosen_indices,  # Store chosen action indices
            'chosen_order': battle_order,       # Store the resulting order
            'state_value': current_state_reward_value,
            'reward': None,                    # Placeholder for reward (to be filled later)
            'next_state_tensor': None          # Placeholder for next state (to be filled later)
        }
        # ---------------------------------------------------------------
        self.logger.debug(
            f"Turn {battle.turn} ({battle_tag}): Stored state/action. Chosen Order: {battle_order}"
        )

        return battle_order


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
    state_processor = GameStateInputProcessor(d_model=config.D_MODEL, max_seq_len=config.MAX_SEQ_LEN).to(device)
    action_model = PokemonActionTransformer(
        d_model=config.D_MODEL, nhead=8, num_encoder_layers=6,
        dim_feedforward=2048, max_seq_len=config.MAX_SEQ_LEN, num_base_actions=config.NUM_BASE_ACTIONS,
        num_gimmick_choices=config.NUM_GIMMICK_CHOICES, dropout=0.1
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
            while len(self.team) < config.MAX_TEAM_SIZE: self.team[f"p1_{len(self.team)+1}"] = MockPokemon("missingno", 0, 0.0)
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
         print(f"  State Tensor Shape: (1, {config.MAX_SEQ_LEN}, {config.D_MODEL})") # Example shape
         print(f"  Action Logits Keys: ['base_action', 'mega', 'z_move', 'dynamax', 'tera']")
         print(f"  Action Indices: {{'base_action': ..., 'mega': ..., ...}}")
         print(f"  Chosen Order: {chosen_order}")


    # --- Saving/Loading (remains the same) ---
    model_save_path = "./transformer_rl_player_test_model.pth"
    print(f"\nSaving model to {model_save_path}...")
    rl_player.save_model(model_save_path)
    print(f"Loading model from {model_save_path}...")
    new_action_model = PokemonActionTransformer(
        d_model=config.D_MODEL, nhead=8, num_encoder_layers=6,
        dim_feedforward=2048, max_seq_len=config.MAX_SEQ_LEN, num_base_actions=config.NUM_BASE_ACTIONS,
        num_gimmick_choices=config.NUM_GIMMICK_CHOICES, dropout=0.1
    ).to(device)
    new_player = TransformerRLPlayer(state_processor, new_action_model, device)
    new_player.load_model(model_save_path)
    import os
    try: os.remove(model_save_path)
    except OSError: pass
    # --- End Saving/Loading ---

    print("\nConceptual example finished.")
# # pokemon_ai/rl_player.py
# import logging
# import numpy as np
# import torch
# import torch.nn.functional as F

# from datetime import datetime
# from pathlib import Path
# from typing import List # Make sure this import is at the top of your file
# from poke_env.player import Player, BattleOrder, ForfeitBattleOrder
# from poke_env.environment.abstract_battle import AbstractBattle
# from poke_env.environment.pokemon import Pokemon
# from poke_env.environment.move import Move
# from poke_env.environment.status import Status
# from poke_env.environment.field import Field
# from poke_env.environment.side_condition import SideCondition
# from gymnasium.spaces import Box, Discrete, Dict # For defining observation/action spaces if needed separately

# from . import config
# from .input_pipeline import GameStateInputProcessor
# from .transformer import PokemonActionTransformer
# from .utils import safe_get
# from .reward_calculator import RewardCalculator

# class TransformerRLPlayer(Player):
#     """
#     A Reinforcement Learning agent using a Transformer model to make decisions
#     within the poke-env framework.
#     """
#     def __init__(
#         self,
#         state_processor: GameStateInputProcessor,
#         action_model: PokemonActionTransformer,
#         device: torch.device = torch.device("cpu"),
#         sample_actions: bool = True, # Whether to sample from logits or take argmax
#         **kwargs
#     ):
#         """
#         Initializes the RL player.

#         Args:
#             state_processor: The initialized GameStateInputProcessor.
#             action_model: The initialized PokemonActionTransformer.
#             device: The torch device to run the model on.
#             sample_actions: If True, sample actions based on model output probabilities.
#                             If False, take the action with the highest probability (argmax).
#             **kwargs: Additional arguments for the base Player class.
#         """
#         super().__init__(**kwargs)

#         LOGS_DIR = Path("logs")
#         LOGS_DIR.mkdir(exist_ok=True)

#         # 1. Get the root logger
#         root_logger = logging.getLogger()
#         root_logger.setLevel(logging.DEBUG) # Set the root logger level (e.g., DEBUG to capture all messages)

#         # Prevent duplicate handlers if this code is run multiple times
#         if not root_logger.handlers:
#             # 2. Create a console handler
#             console_handler = logging.StreamHandler()
#             console_handler.setLevel(logging.INFO) # Set level for console output (e.g., INFO and above)

#             # 3. Create a file handler
#             # You can use different modes like 'a' (append) or 'w' (write, overwriting each run)
#             # Using a timestamp in the filename is often helpful
#             timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#             log_file_path = LOGS_DIR / f"training_{timestamp}.log"
#             file_handler = logging.FileHandler(log_file_path, mode='a')
#             file_handler.setLevel(logging.DEBUG) # Set level for file output (e.g., DEBUG to capture everything)

#             # 4. Create a formatter
#             formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

#             # 5. Add formatter to handlers
#             console_handler.setFormatter(formatter)
#             file_handler.setFormatter(formatter)

#             # 7. Add handlers to the root logger
#             root_logger.addHandler(console_handler)
#             root_logger.addHandler(file_handler)
#         self.state_processor = state_processor.to(device)
#         self.action_model = action_model.to(device)
#         self.device = device
#         self.sample_actions = sample_actions

#         # --- Internal state for RL ---
#         self._current_battle_state_tensor: torch.Tensor | None = None
#         self._last_action_logits: dict[str, torch.Tensor] | None = None # Store logits for training
#         self._last_action_indices: dict[str, int] | None = None # Store chosen indices for training
#         self._last_action_battle_order: BattleOrder | None = None # Store chosen poke-env order
#         self._cumulative_reward: float = 0.0
#         self._current_turn_reward: float = 0.0
        
#         # Track fainted Pokemon for reward calculation
#         self._last_own_fainted: int = 0
#         self._last_opponent_fainted: int = 0
        
#         # Initialize reward calculator
#         self.reward_calculator = RewardCalculator()

#         # Optional: Define Gym-like spaces if integrating with RL libraries expecting them
#         self.observation_space = Box(low=-np.inf, high=np.inf, shape=(config.MAX_SEQ_LEN, config.D_MODEL), dtype=np.float32)
#         # Define action space based on model output heads
#         self.action_space = Dict({
#             "base_action": Discrete(config.NUM_BASE_ACTIONS),
#             "mega": Discrete(config.NUM_GIMMICK_CHOICES),
#             "z_move": Discrete(config.NUM_GIMMICK_CHOICES),
#             "dynamax": Discrete(config.NUM_GIMMICK_CHOICES),
#             "tera": Discrete(config.NUM_GIMMICK_CHOICES)
#         })

#     # --------------------------------------------
#     # Action Mapping (_map_action_to_battle_order and helpers)
#     # --------------------------------------------

#     def _map_action_to_battle_order(self, action_indices: dict, battle: AbstractBattle) -> BattleOrder:
#         """
#         Converts the chosen action indices (from model output) into a
#         poke-env BattleOrder object, trying to find a valid action.

#         Args:
#             action_indices: Dictionary containing indices for base_action, mega, etc.
#                             e.g., {'base_action': 2, 'mega': 1, ...}
#             battle: The current battle state from poke-env.

#         Returns:
#             A BattleOrder object representing the chosen action, or a default order if the
#             chosen action is invalid.
#         """
#         base_action_idx = action_indices['base_action']
#         # Gimmick flags (1 if gimmick is chosen, 0 otherwise)
#         use_mega = action_indices.get('mega', 0) == 1
#         use_z = action_indices.get('z_move', 0) == 1
#         use_dynamax = action_indices.get('dynamax', 0) == 1
#         use_tera = action_indices.get('tera', 0) == 1

#         # --- Validate Gimmick Combinations and Availability ---
#         # Cannot use multiple gimmicks at once (except Tera + Dynamax?)
#         num_gimmicks = sum([use_mega, use_z, use_dynamax]) # Tera can sometimes combine
#         if num_gimmicks > 1:
#             # Invalid combination, default to no gimmick for this attempt
#             use_mega = use_z = use_dynamax = False
#         if use_tera and num_gimmicks > 0 and not use_dynamax: # Tera only combos with dynamax?
#             use_tera = False # Disable tera if combined invalidly

#         # Check battle state availability
#         can_mega = battle.can_mega_evolve
#         can_z = battle.can_z_move and battle.active_pokemon and battle.active_pokemon.can_z_move
#         can_dynamax = battle.can_dynamax and battle.active_pokemon is not None and not battle.active_pokemon.is_dynamaxed
#         can_tera = battle.can_tera

#         # Turn off flags if gimmick is selected but not available
#         if use_mega and not can_mega: use_mega = False
#         if use_z and not can_z: use_z = False
#         if use_dynamax and not can_dynamax: use_dynamax = False
#         if use_tera and not can_tera: use_tera = False

#         # --- Action Mapping Logic ---
#         num_available_moves = len(battle.available_moves)
#         num_available_switches = len(battle.available_switches)
#         order = None

#         # Validate base action index
#         if not (0 <= base_action_idx < 4 + num_available_switches):
#             self.logger.warning(
#                 f"Turn {battle.turn}: Invalid base action index {base_action_idx}. "
#                 f"Available Moves: {num_available_moves}, Switches: {num_available_switches}."
#             )
#             # Fallback to first available move or switch
#             if battle.available_moves:
#                 return self.create_order(battle.available_moves[0])
#             elif battle.available_switches:
#                 return self.create_order(battle.available_switches[0])
#             else:
#                 return ForfeitBattleOrder()

#         # 1. Try mapping to a move
#         if 0 <= base_action_idx < 4:
#             if base_action_idx < num_available_moves:
#                 move = battle.available_moves[base_action_idx]
#                 # Special handling for Z-moves and Max moves if chosen
#                 if use_z and move in battle.active_pokemon.can_z_move:
#                     # Find the corresponding Z-move
#                     pass # Handled by create_order with z_move=True flag
#                 elif use_dynamax and move.category != Move.STATUS:
#                     # Dynamaxing transforms the move
#                     pass # Handled by create_order with dynamax=True flag
#                 elif use_dynamax and move.category == Move.STATUS:
#                     # Status moves become Max Guard when Dynamaxing
#                     move = Move('maxguard', battle=battle)

#                 # Create the order, letting create_order handle gimmick compatibility
#                 order = self.create_order(
#                     move,
#                     mega=use_mega,
#                     z_move=use_z,
#                     dynamax=use_dynamax,
#                     terastallize=use_tera
#                 )

#         # 2. Try mapping to a switch
#         elif 4 <= base_action_idx < 4 + num_available_switches:
#             switch_idx = base_action_idx - 4
#             if switch_idx < num_available_switches:
#                 switch_target = battle.available_switches[switch_idx]
#                 # Tera can be used on switch-in
#                 order = self.create_order(switch_target, terastallize=use_tera)

#         # 3. Handle Invalid Action or Forced Actions
#         if order is None:
#             self.logger.warning(
#                 f"Turn {battle.turn}: Failed to create valid order for action "
#                 f"(Base Idx: {base_action_idx}, Gimmicks: M:{use_mega}, Z:{use_z}, D:{use_dynamax}, T:{use_tera}). "
#                 f"Available Moves: {num_available_moves}, Switches: {num_available_switches}."
#             )
#             # Fallback to a default valid action
#             if battle.available_moves:
#                 self.logger.warning("Falling back to first available move.")
#                 return self.create_order(battle.available_moves[0])
#             elif battle.available_switches:
#                 self.logger.warning("Falling back to first available switch.")
#                 return self.create_order(battle.available_switches[0])
#             else:
#                 self.logger.error(f"Turn {battle.turn}: No valid actions available! Forfeiting.")
#                 return ForfeitBattleOrder()

#         return order


#     # --------------------------------------------
#     # Main Agent Logic (choose_move)
#     # --------------------------------------------

#     def choose_move(self, battle: AbstractBattle) -> BattleOrder:
#         """
#         Main method called by poke-env to choose an action for the current turn.
#         """
#         # 1. Check for edge cases (force switch, wait, game over)
#         self._update_rewards(battle=battle)
#         if battle.finished:
#             return ForfeitBattleOrder()
#         if battle.force_switch:
#             # If forced switch, must choose a switch action.
#             # If wait, the game is waiting, no action needed (usually pass/default).
#             # The standard choose_default_move handles these.
#             # However, we might want our model to predict the switch even when forced.
#             return self.choose_default_move()
#             # pass # Continue to model prediction, fallback logic handles forced switch if needed

#         # 2. Process battle state directly using GameStateInputProcessor
#         state_tensor = self.state_processor(battle, device=self.device)
#         self._current_battle_state_tensor = state_tensor

#         # 3. Get action logits from the Transformer model
#         self.action_model.eval()
#         with torch.no_grad():
#             action_logits = self.action_model(state_tensor)

#         # 4. Create action masks based on available actions
#         num_available_moves = len(battle.available_moves)
#         num_available_switches = len(battle.available_switches)
        
#         # Create mask for base actions (moves + switches)
#         base_action_mask = torch.zeros(config.NUM_BASE_ACTIONS, device=self.device)
#         # Enable valid move indices (0-3)
#         base_action_mask[:num_available_moves] = 1.0
#         # Enable valid switch indices (4 to 4 + num_available_switches - 1)
#         if num_available_switches > 0:
#             base_action_mask[4:4 + num_available_switches] = 1.0

#         # Create masks for gimmicks
#         mega_mask = torch.tensor([1.0 if battle.can_mega_evolve else 0.0], device=self.device)
#         z_move_mask = torch.tensor([1.0 if battle.can_z_move and battle.active_pokemon and battle.active_pokemon.can_z_move else 0.0], device=self.device)
#         dynamax_mask = torch.tensor([1.0 if battle.can_dynamax and battle.active_pokemon and not battle.active_pokemon.is_dynamaxed else 0.0], device=self.device)
#         tera_mask = torch.tensor([1.0 if battle.can_tera else 0.0], device=self.device)

#         # 5. Apply masks to logits
#         masked_logits = {
#             'base_action': action_logits['base_action'] + (1 - base_action_mask) * -1e9,  # Large negative value for masked actions
#             'mega': action_logits['mega'] + (1 - mega_mask) * -1e9,
#             'z_move': action_logits['z_move'] + (1 - z_move_mask) * -1e9,
#             'dynamax': action_logits['dynamax'] + (1 - dynamax_mask) * -1e9,
#             'tera': action_logits['tera'] + (1 - tera_mask) * -1e9
#         }

#         self._last_action_logits = {k: v.cpu() for k, v in masked_logits.items()}

#         # 6. Sample or select action indices from masked logits
#         chosen_indices = {}
#         for action_type, logits in masked_logits.items():
#             # Apply softmax to get probabilities
#             probs = F.softmax(logits.squeeze(0), dim=-1)

#             if self.sample_actions:
#                 # Sample from the probability distribution
#                 action_index = torch.multinomial(probs, 1).item()
#             else:
#                 # Choose the action with the highest probability (argmax)
#                 action_index = torch.argmax(probs, dim=-1).item()

#             chosen_indices[action_type] = action_index

#         self._last_action_indices = chosen_indices

#         # 7. Map chosen indices to a poke-env BattleOrder
#         battle_order = self._map_action_to_battle_order(chosen_indices, battle)
#         self._last_action_battle_order = battle_order

#         # 8. Update internal reward tracking
#         self._current_turn_reward = 0.0

#         self.logger.debug(
#             f"Turn {battle.turn}: Chosen Action Indices: {chosen_indices}, "
#             f"Mapped Order: {battle_order}"
#         )

#         return battle_order

#     # --------------------------------------------
#     # Reset Method (For RL episode starts)
#     # --------------------------------------------
#     def reset(self):
#         """Resets internal RL state variables."""
#         self._current_battle_state_tensor = None
#         self._last_action_logits = None
#         self._last_action_indices = None
#         self._last_action_battle_order = None
#         self._cumulative_reward = 0.0
#         self._current_turn_reward = 0.0
#         self._last_own_fainted = 0
#         self._last_opponent_fainted = 0
#         self.reset_battles()
#         # Note: poke-env handles resetting the actual battle environment

#     # --------------------------------------------
#     # Utility/Helper methods
#     # --------------------------------------------
#     def get_last_state_action_reward(self):
#         """Returns the stored state, action, and potentially reward info for training."""
#         # This might be called by an external training loop
#         # Ensure you handle the case where these haven't been set yet (e.g., first turn)
#         return {
#             "state_tensor": self._current_battle_state_tensor,
#             "action_logits": self._last_action_logits,
#             "action_indices": self._last_action_indices,
#             "chosen_order": self._last_action_battle_order,
#             "turn_reward": self._current_turn_reward, # Reward computed AFTER the step
#             "cumulative_reward": self._cumulative_reward
#         }
    
#     def save_model(self, path: str):
#         """
#         Saves the state dictionary of the action model.

#         Args:
#             path: The file path where the model state_dict should be saved.
#                 Should typically have a .pt or .pth extension.
#         """
#         if self.action_model:
#             try:
#                 torch.save(self.action_model.state_dict(), path)
#                 self.logger.info(f"Action model saved successfully to {path}")
#             except Exception as e:
#                 self.logger.error(f"Error saving action model to {path}: {e}")
#         else:
#             self.logger.warning("Attempted to save model, but action_model is None.")

#     def load_model(self, path: str):
#         """
#         Loads the state dictionary into the action model.

#         Args:
#             path: The file path from which to load the model state_dict.
#         """
#         if self.action_model:
#             try:
#                 self.action_model.load_state_dict(torch.load(path, map_location=self.device))
#                 self.action_model.to(self.device) # Ensure model is on the correct device
#                 self.action_model.eval() # Default to evaluation mode after loading
#                 self.logger.info(f"Action model loaded successfully from {path} and set to eval mode.")
#             except FileNotFoundError:
#                 self.logger.error(f"Error loading model: File not found at {path}")
#             except Exception as e:
#                 self.logger.error(f"Error loading action model from {path}: {e}")
#         else:
#             self.logger.warning("Attempted to load model, but action_model is None.")

#     def set_train_mode(self, training: bool = True):
#         """
#         Sets the action model to training or evaluation mode.

#         Args:
#             training: If True, set to training mode, otherwise set to evaluation mode.
#         """
#         if self.action_model:
#             if training:
#                 self.action_model.train()
#                 self.logger.debug("Action model set to training mode.")
#             else:
#                 self.action_model.eval()
#                 self.logger.debug("Action model set to evaluation mode.")
#         else:
#             self.logger.warning("Attempted to set train mode, but action_model is None.")

#     def _update_rewards(self, battle: AbstractBattle):
#         """
#         Updates the internal reward tracking based on the current battle state.
#         Called after each action to update the cumulative and turn rewards.
#         """
#         # Calculate reward for the current state using RewardCalculator
#         current_reward = self.reward_calculator.calculate_reward(
#             battle,
#             self._last_own_fainted,
#             self._last_opponent_fainted
#         )
        
#         # Update turn reward (difference from previous state)
#         self._current_turn_reward = current_reward - self._cumulative_reward
        
#         # Update cumulative reward
#         self._cumulative_reward = current_reward
        
#         # Update fainted counts for next reward calculation
#         self._last_own_fainted = sum(1 for p in battle.team.values() if p.fainted)
#         self._last_opponent_fainted = sum(1 for p in battle.opponent_team.values() if p.fainted)

#     async def stop_listening(self):
#         """Stops listening for battle messages and cleans up resources."""
#         try:
#             # Stop the websocket connection
#             if hasattr(self, '_ws'):
#                 await self._ws.close()
            
#             # Process any remaining battles
#             for battle_tag, battle in list(self.battles.items()):
#                 if battle.finished:
#                     # Update rewards one last time
#                     self._update_rewards(battle)
#                     # Remove from tracking
#                     del self.battles[battle_tag]
            
#             # Clear any remaining battles
#             self.battles.clear()
            
#             # Reset internal state
#             self.reset()
            
#             self.logger.info("Successfully stopped listening and cleaned up resources")
#         except Exception as e:
#             self.logger.error(f"Error during stop_listening: {e}")
#             # Try to clean up as much as possible even if there was an error
#             self.battles.clear()
#             self.reset()

# # --- End of TransformerRLPlayer class ---

# # Example Usage (Conceptual - usually done in a training script)
# if __name__ == '__main__':

#     print("Setting up conceptual example...")

#     # 1. Initialize components
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     print(f"Using device: {device}")

#     state_processor = GameStateInputProcessor(d_model=config.D_MODEL, max_seq_len=config.MAX_SEQ_LEN).to(device)
#     action_model = PokemonActionTransformer(
#         d_model=config.D_MODEL,
#         nhead=8,
#         num_encoder_layers=6,
#         dim_feedforward=2048,
#         max_seq_len=config.MAX_SEQ_LEN,
#         num_base_actions=config.NUM_BASE_ACTIONS,
#         num_gimmick_choices=config.NUM_GIMMICK_CHOICES,
#         dropout=0.1
#     ).to(device)

#     # 2. Create the Player
#     # Normally, you'd provide a team here, e.g., using PlayerConfiguration
#     rl_player = TransformerRLPlayer(
#         state_processor=state_processor,
#         action_model=action_model,
#         device=device,
#         sample_actions=True, # Sample during training/exploration
#         # player_configuration=PlayerConfiguration("MyRLPlayer", None), # Add avatar/password if needed
#         # team=team_builder.build_team() or "path/to/packed/team.txt"
#         battle_format="gen9randombattle" # Example format
#     )

#     # 3. (Conceptual) Simulate interaction in a training loop
#     # This part would normally involve the poke-env event loop (`player.play_against`, `env.step`, etc.)

#     # --- Mock Battle Object (for demonstration of state processing) ---
#     # In a real scenario, poke-env provides the battle object.
#     # Creating a realistic mock AbstractBattle is complex, so this is highly simplified.
#     class MockPokemon:
#         def __init__(self, species, level, hp_frac, status=None, item=None, ability=None, moves=None, types=None, stats=None, boosts=None, terastallized=False, tera_type=None, effects=None):
#             self.species = species
#             self.level = level
#             self._current_hp_fraction = hp_frac
#             self.status = status
#             self.item = item
#             self.ability = ability
#             self.moves = {m: Move(m, battle=None) for m in (moves or [])} # Simplified Move object mapping
#             self.types = tuple(types) if types else ('normal', None)
#             self.stats = stats or {'atk': 100, 'def': 100, 'spa': 100, 'spd': 100, 'spe': 100}
#             self.boosts = boosts or {'atk': 0, 'def': 0, 'spa': 0, 'spd': 0, 'spe': 0, 'accuracy': 0, 'evasion': 0}
#             self.terastallized = terastallized
#             self.tera_type = tera_type if terastallized else None
#             self.effects = effects or []
#             self.is_dynamaxed = False # Add missing attribute
#             self.maybe_trapped = False
#             self.trapped = False
#             self.can_z_move = False # Simplified
#             self.available_z_moves = [] # Simplified

#         @property
#         def current_hp_fraction(self):
#             return self._current_hp_fraction

#     class MockBattle(AbstractBattle):
#         # Implement necessary abstract methods and attributes with mock data
#         def __init__(self):
#             self._turn = 5
#             self._player_role = "p1" # Necessary for Player internal logic
#             self._player_username = "MyRLPlayer"
#             self._opponent_username = "Opponent"

#             # Simplified team setup
#             self.active_pokemon = MockPokemon("pikachu", 80, 0.8, status=Status.PSN, item="lightball", ability="static", moves=["thunderbolt", "quickattack", "irontail", "volttackle"], types=["electric"], terastallized=False)
#             self.team = {
#                 "p1a": self.active_pokemon,
#                 "p1b": MockPokemon("charizard", 85, 1.0, item="charcoal", ability="blaze", moves=["flamethrower", "airslash", "solarbeam"], types=["fire", "flying"]),
#                 "p1c": MockPokemon("snorlax", 88, 0.3, status=Status.SLP, item="leftovers", ability="thickfat", moves=["bodyslam", "rest", "curse", "earthquake"], types=["normal"]),
#                 # Add more up to MAX_TEAM_SIZE if needed
#             }
#             while len(self.team) < config.MAX_TEAM_SIZE:
#                  self.team[f"p1_{len(self.team)+1}"] = MockPokemon("missingno", 0, 0.0) # Pad

#             # Simplified opponent state
#             self.opponent_active_pokemon = MockPokemon("gengar", 82, 0.6, ability="cursedbody", types=["ghost", "poison"])
#             self.opponent_team = {
#                 "p2a": self.opponent_active_pokemon,
#                 "p2b": MockPokemon("machamp", 84, 1.0, ability="guts", types=["fighting"]),
#                 # Add more known/unknown opponent Pokemon
#             }
#             self.opponent_team_size = 6 # Assume full team for opponent

#             # Simplified conditions
#             self.side_conditions = {SideCondition.STEALTH_ROCK: 1}
#             self.opponent_side_conditions = {SideCondition.SPIKES: 2}
#             self.fields = {Field.ELECTRIC_TERRAIN}
#             self.weather = None # Field.SUNNYDAY?

#             # Simplified request info
#             self.available_moves = list(self.active_pokemon.moves.values()) # Simplified
#             self.available_switches = [p for p in self.team.values() if p != self.active_pokemon and p.current_hp_fraction > 0 and p.species != 'missingno']
#             self.can_mega_evolve = False # Example
#             self.can_z_move = False # Example
#             self.can_dynamax = True # Example
#             self.can_tera = True # Example
#             self.force_switch = False
#             self.wait = None
#             self._finished = False

#         # Implement required properties/methods from AbstractBattle
#         @property
#         def finished(self) -> bool: return self._finished
#         @property
#         def lost(self) -> bool | None: return False if not self._finished else None # Simplified
#         @property
#         def won(self) -> bool | None: return False if not self._finished else None # Simplified
#         @property
#         def turn(self) -> int: return self._turn
#         # ... add other required properties/methods if necessary for testing choose_move

#     mock_battle = MockBattle()
#     print("\nMock Battle instance created.")

#     # 4. Test choose_move
#     print("\nCalling choose_move...")
#     rl_player.reset() # Reset internal state
#     chosen_order = rl_player.choose_move(mock_battle)
#     print(f"Chosen Order: {chosen_order}")

#     # 5. Inspect stored state/action info (after choose_move)
#     last_data = rl_player.get_last_state_action_reward()
#     print("\nLast State/Action Info:")
#     print(f"  State Tensor Shape: {last_data['state_tensor'].shape if last_data['state_tensor'] is not None else 'None'}")
#     print(f"  Action Logits Keys: {list(last_data['action_logits'].keys()) if last_data['action_logits'] else 'None'}")
#     print(f"  Action Indices: {last_data['action_indices']}")
#     print(f"  Chosen Order: {last_data['chosen_order']}")

#     # 6. Test saving/loading
#     model_save_path = "./transformer_rl_player_test_model.pth"
#     print(f"\nSaving model to {model_save_path}...")
#     rl_player.save_model(model_save_path)

#     print(f"Loading model from {model_save_path}...")
#     # Create a new instance to test loading into a fresh model
#     new_action_model = PokemonActionTransformer(
#         d_model=config.D_MODEL, nhead=8, num_encoder_layers=6,
#         dim_feedforward=2048, max_seq_len=config.MAX_SEQ_LEN, num_base_actions=config.NUM_BASE_ACTIONS,
#         num_gimmick_choices=config.NUM_GIMMICK_CHOICES, dropout=0.1
#     ).to(device)
#     new_player = TransformerRLPlayer(state_processor, new_action_model, device)
#     new_player.load_model(model_save_path)

#     # Clean up the dummy file
#     import os
#     try:
#         os.remove(model_save_path)
#         print(f"Cleaned up {model_save_path}")
#     except OSError as e:
#         print(f"Error removing temporary model file: {e}")

#     print("\nConceptual example finished.")
