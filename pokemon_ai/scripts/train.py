# pokemon_ai/scripts/train.py
import torch
import asyncio
import logging
import json
import numpy as np # For win percentage calculation

from datetime import datetime
from pathlib import Path
from poke_env.player.random_player import RandomPlayer
from poke_env.player.player import Player # For type hinting
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.environment.abstract_battle import AbstractBattle

# Updated imports for new structure
from pokemon_ai.agents.rl_agent import TransformerRLPlayer # User's custom agent
from pokemon_ai.training.ppo_trainer import PokemonRLTrainer
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.config import settings
from heuristic_bot_v2 import HeuristicBotV2

# --- Configuration ---
BATTLE_FORMAT = "gen9randombattle"
LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)
MAX_CONCURRENT_BATTLES = 1

BATCH_SIZE = 512

NUM_EPISODES = 10000 # Total number of training episodes/steps
SAVE_INTERVAL = 500 # Save checkpoint every N episodes
STEP_TIMEOUT = 600 # Max seconds to wait for a batch of battles

# New Tier Configuration for opponents
WIN_PERCENTAGE_THRESHOLD = 0.70 # Win X% of games to advance to the next tier
EPISODES_PER_TIER_EVAL = 50 # Evaluate win rate every N (outer loop) episodes

TIER_1_OPPONENT_ID = "random_player"
TIER_2_OPPONENT_ID = "heuristic_player_v2"
TIER_3_OPPONENT_ID = "rl_player_self_play"

# Configure logging
LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler)


class BattleLogger:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def end_battle(self, battle_tag: str, final_reward: float, winner: str, total_turns: int):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        battle_log = {
            "battle_tag": battle_tag,
            "end_time": timestamp,
            "final_reward": final_reward,
            "winner": winner,
            "total_turns": total_turns
        }
        log_file = self.log_dir / f"battle_{battle_tag}_{timestamp}.json"
        try:
            with open(log_file, 'w') as f:
                json.dump(battle_log, f, indent=2)
            logger.info(f"Battle log saved to {log_file}")
        except Exception as e:
            logger.error(f"Failed to save battle log for {battle_tag}: {e}")


class BattleManager:
    # Based on the "old version" structure provided by the user
    def __init__(self, rl_player: TransformerRLPlayer):
        self.rl_player = rl_player
        self.opponent: Player | None = None
        self.current_opponent_tier_id = TIER_1_OPPONENT_ID # Start with Tier 1
        self.battle_logger = BattleLogger(LOGS_DIR / "battles")
        
        # Call synchronous setup once during initialization.
        # This assumes _setup_opponent does not perform any 'await' operations.
        self._setup_opponent() 
        logger.info(f"BattleManager initialized. Initial opponent tier: {self.current_opponent_tier_id}, Type: {type(self.opponent).__name__}")

    def _setup_opponent(self): # This method remains synchronous
        """
        Sets up the opponent based on self.current_opponent_tier_id.
        This method DOES NOT stop the previous opponent. Stopping is handled
        by the async switch_to_next_tier method.
        Assumes player instantiation handles its own connection (e.g., start_listening=True is default in poke-env).
        """
        logger.info(f"BattleManager: Configuring opponent for tier: {self.current_opponent_tier_id}")
        
        rl_player_username = getattr(self.rl_player, 'username', None)
        if rl_player_username is None:
            logger.warning("BattleManager: rl_player.username is not yet set for self-play opponent config. Using default.")
            rl_player_username = "rl_player_default_username" 

        if self.current_opponent_tier_id == TIER_1_OPPONENT_ID:
            self.opponent = RandomPlayer(
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES
            )
        elif self.current_opponent_tier_id == TIER_2_OPPONENT_ID:
            self.opponent = HeuristicBotV2(
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES
            )
        elif self.current_opponent_tier_id == TIER_3_OPPONENT_ID:
            opponent_model = PokemonActionTransformer(
                d_model=settings.D_MODEL, nhead=settings.N_HEAD,
                num_encoder_layers=settings.NUM_ENCODER_LAYERS,
                dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
                num_base_actions=settings.NUM_BASE_ACTIONS,
                num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT
            ).to(self.rl_player.device)
            opponent_model.load_state_dict(self.rl_player.action_model.state_dict())

            opponent_player_config = None
            rl_player_config_attr = getattr(self.rl_player, 'player_configuration', None)
            if rl_player_config_attr is not None:
                 try:
                     from poke_env.player import PlayerConfiguration as PokeEnvPlayerConfig
                     opponent_player_config = PokeEnvPlayerConfig(f"{rl_player_username}_self_play", None)
                 except ImportError:
                     logger.warning("Could not import PlayerConfiguration for self-play opponent.")
            
            self.opponent = TransformerRLPlayer(
                state_processor=self.rl_player.state_processor,
                action_model=opponent_model,
                device=self.rl_player.device,
                sample_actions=True,
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES,
                player_configuration=opponent_player_config
            )
        else:
            logger.error(f"BattleManager: Unknown opponent tier ID: {self.current_opponent_tier_id}. Defaulting to RandomPlayer.")
            self.current_opponent_tier_id = TIER_1_OPPONENT_ID
            self.opponent = RandomPlayer(
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES
            )
        opponent_type_name = type(self.opponent).__name__ if self.opponent else "None"
        logger.info(f"BattleManager: Opponent set to {opponent_type_name}")
        self.opponent.logger.setLevel(logging.WARNING)

    async def switch_to_next_tier(self): # This method is async
        """Stops the current opponent, advances the tier, and sets up the new opponent."""
        current_opponent_name_for_log = type(self.opponent).__name__ if self.opponent else "None"
        logger.info(f"BattleManager: Attempting to switch from tier {self.current_opponent_tier_id} (opponent: {current_opponent_name_for_log})")

        # Stop the current opponent (async operation)
        if self.opponent and hasattr(self.opponent, 'stop_listening'):
            logger.info(f"BattleManager: Stopping current opponent {current_opponent_name_for_log}...")
            try:
                await self.opponent.stop_listening() 
                logger.info(f"BattleManager: Stopped opponent {current_opponent_name_for_log}.")
            except Exception as e:
                logger.error(f"BattleManager: Error stopping opponent {current_opponent_name_for_log}: {e}")
        
        self.opponent = None # Clear opponent before setting up new one

        # Determine next tier
        tier_switched_successfully = False
        if self.current_opponent_tier_id == TIER_1_OPPONENT_ID:
            self.current_opponent_tier_id = TIER_2_OPPONENT_ID
            tier_switched_successfully = True
        elif self.current_opponent_tier_id == TIER_2_OPPONENT_ID:
            self.current_opponent_tier_id = TIER_3_OPPONENT_ID
            tier_switched_successfully = True
        elif self.current_opponent_tier_id == TIER_3_OPPONENT_ID:
            logger.info("BattleManager: Already at Tier 3 (self-play). Will refresh opponent model.")
            tier_switched_successfully = True 
        else:
            logger.error(f"BattleManager: Unknown current tier {self.current_opponent_tier_id}, cannot switch.")
            return False 

        # Setup new opponent (synchronous call)
        if tier_switched_successfully:
            self._setup_opponent() 
            if self.opponent:
                new_opponent_name = type(self.opponent).__name__
                logger.info(f"BattleManager: Switched to tier {self.current_opponent_tier_id}. New opponent: {new_opponent_name}.")
                # Assuming player auto-connects, give a brief moment for connection
                # No explicit connection check here as is_connected is problematic for user's player
                await asyncio.sleep(0.5) 
            else:
                logger.error(f"BattleManager: Failed to set up new opponent for tier {self.current_opponent_tier_id} after switch.")
                return False 
        return tier_switched_successfully


async def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Main: Using device: {device}")

    state_processor = GameStateInputProcessor(
        d_model=settings.D_MODEL,
        max_seq_len=settings.MAX_SEQ_LEN
    ).to(device)

    action_model = PokemonActionTransformer(
        d_model=settings.D_MODEL, nhead=settings.N_HEAD,
        num_encoder_layers=settings.NUM_ENCODER_LAYERS,
        dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
        num_base_actions=settings.NUM_BASE_ACTIONS,
        num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT
    ).to(device)

    # Assuming rl_player starts its listening loop on instantiation (default poke-env behavior)
    rl_player = TransformerRLPlayer(
        state_processor=state_processor, action_model=action_model, device=device,
        sample_actions=True, battle_format=BATTLE_FORMAT,
        server_configuration=LOCAL_SERVER_CONFIG,
        max_concurrent_battles=MAX_CONCURRENT_BATTLES
    )
    logger.info(f"Main: RL Player {type(rl_player).__name__} created. Allowing time for automatic connection/login...")
    # Sleep to allow rl_player's (assumed automatic) connection process to complete and username to be set.
    await asyncio.sleep(0.75) 
    # Log username; avoid .is_connected due to reported AttributeErrors
    logger.info(f"Main: RL Player username: {rl_player.username if rl_player.username else 'Not set/Default'}.")


    trainer = PokemonRLTrainer(
        player=rl_player, learning_rate=settings.LEARNING_RATE, gamma=settings.GAMMA,
        gae_lambda=settings.GAE_LAMBDA, clip_ratio=settings.CLIP_RATIO,
        value_coef=settings.VALUE_COEF, entropy_coef=settings.ENTROPY_COEF,
        max_grad_norm=settings.MAX_GRAD_NORM, win_bonus=settings.REWARD_VICTORY_FACTOR,
        loss_penalty=-settings.REWARD_VICTORY_FACTOR, device=device,
        n_steps=BATCH_SIZE, batch_size=BATCH_SIZE, n_epochs=settings.PPO_EPOCHS
    )

    battle_manager = BattleManager(rl_player) # Synchronous instantiation based on "old version"

    wins_current_tier = 0
    battles_in_current_tier_eval_period = 0 

    logger.info(f"Main: Starting training for {NUM_EPISODES} 'training steps' (outer loop iterations)...")
    try:
        for episode_step in range(NUM_EPISODES): # Each "episode" is one training step/iteration
            current_opponent_id_log = battle_manager.current_opponent_tier_id
            opponent_type_name_log = type(battle_manager.opponent).__name__ if battle_manager.opponent else "None"
            logger.info(f"--- Training Step {episode_step + 1}/{NUM_EPISODES} (Opponent Tier: {current_opponent_id_log}, Type: {opponent_type_name_log}) ---")
            step_start_time = asyncio.get_event_loop().time() # Renamed from episode_start_time

            # Tier progression check. EPISODES_PER_TIER_EVAL refers to outer loop steps.
            if (episode_step > 0) and (episode_step % EPISODES_PER_TIER_EVAL == 0):
                if battles_in_current_tier_eval_period > 0: 
                    win_rate = wins_current_tier / battles_in_current_tier_eval_period
                    logger.info(f"Main: Tier Evaluation after {EPISODES_PER_TIER_EVAL} steps: "
                                f"Win rate against {current_opponent_id_log} ({opponent_type_name_log}) "
                                f"over last {battles_in_current_tier_eval_period} battles: {win_rate:.2%}")

                    if win_rate >= WIN_PERCENTAGE_THRESHOLD:
                        if current_opponent_id_log != TIER_3_OPPONENT_ID: 
                            logger.info(f"Main: Win rate {win_rate:.2%} >= threshold. Advancing to next opponent tier.")
                            await battle_manager.switch_to_next_tier()
                        elif current_opponent_id_log == TIER_3_OPPONENT_ID: 
                            logger.info(f"Main: Win rate {win_rate:.2%} on Tier 3. Refreshing self-play opponent model.")
                            await battle_manager.switch_to_next_tier() # Will re-run _setup_opponent
                    else:
                        logger.info(f"Main: Win rate {win_rate:.2%} < threshold. Staying on tier {current_opponent_id_log}.")
                else:
                    logger.info("Main: Tier evaluation period ended, but no battles were counted. Staying on current tier.")
                
                wins_current_tier = 0
                battles_in_current_tier_eval_period = 0
            
            # --- BATTLE PHASE ---
            if not battle_manager.opponent:
                logger.error("Main: CRITICAL - No opponent set in BattleManager. Skipping battles for this step.")
                await asyncio.sleep(5)
                continue
            
            opponent_for_battle_log = type(battle_manager.opponent).__name__
            logger.info(f"Main: Initiating {MAX_CONCURRENT_BATTLES} battles against {opponent_for_battle_log}...")
            try:
                await rl_player.battle_against(
                    battle_manager.opponent, 
                    n_battles=MAX_CONCURRENT_BATTLES
                )
                await asyncio.sleep(1.0) 
            except Exception as start_err:
                logger.exception(f"Main: Failed to initiate battles for training step {episode_step + 1}: {start_err}")
                continue 

            active_battles = set(rl_player.battles.keys())
            if not active_battles:
                logger.warning("Main: No battles were started in this step. Skipping active battle processing.")
            else:
                logger.info(f"Main: Started {len(active_battles)} battles. Waiting for completion...")
                
                battles_completed_in_step = 0
                while active_battles:
                    if asyncio.get_event_loop().time() - step_start_time > STEP_TIMEOUT:
                        logger.warning(f"Main: Battle phase timeout for step {episode_step + 1}. {len(active_battles)} battles remaining.")
                        active_battles.clear() 
                        break

                    for battle_tag in list(active_battles): 
                        battle = rl_player.battles.get(battle_tag)
                        if battle is None:
                            active_battles.discard(battle_tag)
                            continue
                        if battle.finished:
                            active_battles.discard(battle_tag)
                            battles_completed_in_step += 1
                            battles_in_current_tier_eval_period += 1 # Count for tier progression
                            if battle.won:
                                wins_current_tier += 1
                    if active_battles:
                        await asyncio.sleep(0.5)
                logger.info(f"Main: {battles_completed_in_step} battles finished in this step's active loop.")

            # --- DATA PROCESSING PHASE ---
            logger.info("Main: Processing battle data for completed battles in this step...")
            completed_battles_snapshot = rl_player.battles.copy()
            total_rewards_for_step = []
            trajectories_processed_in_step = 0
            
            for battle_tag, battle_obj in completed_battles_snapshot.items():
                if not battle_obj.finished:
                    continue
                try:
                    trajectory = trainer.process_battle_experience(battle_obj)
                    if trajectory:
                        trainer.rollout_buffer.add_trajectory(trajectory)
                        total_reward_for_battle = sum(trajectory.rewards)
                        total_rewards_for_step.append(total_reward_for_battle)
                        trajectories_processed_in_step += 1
                        winner = "rl_player" if battle_obj.won else ("opponent" if battle_obj.lost else "draw")
                        battle_manager.battle_logger.end_battle(
                            battle_tag=battle_tag,
                            final_reward=total_reward_for_battle,
                            winner=winner,
                            total_turns=battle_obj.turn
                        )
                except Exception as process_err:
                    logger.exception(f"Main: Error processing battle data for {battle_tag}: {process_err}")
            
            if trajectories_processed_in_step > 0:
                avg_reward_for_step = sum(total_rewards_for_step) / trajectories_processed_in_step
                logger.info(f"Main: Training Step {episode_step + 1} Data Summary: Avg reward: {avg_reward_for_step:.2f} from {trajectories_processed_in_step} trajectories.")
            elif len(completed_battles_snapshot) > 0:
                 logger.info(f"Main: Training Step {episode_step + 1}: {len(completed_battles_snapshot)} battles in snapshot, no trajectories processed.")
            else:
                logger.info(f"Main: Training Step {episode_step + 1}: No battles in snapshot to process.")

            # --- TRAINING PHASE ---
            if trainer.should_update():
                logger.info(f"Main: Starting policy update (Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps})...")
                try:
                    trainer.update_policy()
                    logger.info("Main: Policy update completed successfully.")
                    if battle_manager.current_opponent_tier_id == TIER_3_OPPONENT_ID:
                        logger.info("Main: Policy updated during self-play. Refreshing self-play opponent model.")
                        await battle_manager.switch_to_next_tier() # This will stop old, re-setup with new model state
                except Exception as train_err:
                    logger.exception(f"Main: Error during policy update: {train_err}")
            else:
                logger.info(f"Main: Not enough data for update. Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps}")

            rl_player.battles.clear() # From original script
            if hasattr(rl_player, 'battle_data') and isinstance(rl_player.battle_data, dict):
                 rl_player.battle_data.clear() # From original script

            if (episode_step + 1) % SAVE_INTERVAL == 0:
                checkpoint_dir = Path("checkpoints")
                checkpoint_dir.mkdir(exist_ok=True)
                checkpoint_path = checkpoint_dir / f"model_episode_{episode_step + 1}.pt"
                trainer.save_checkpoint(str(checkpoint_path))
                logger.info(f"Main: Checkpoint saved to {checkpoint_path}")

            await asyncio.sleep(0.1) 

    except KeyboardInterrupt:
        logger.info("Main: Training interrupted by user.")
    except Exception as e:
        logger.exception(f"Main: An unexpected error occurred during training: {e}")
    finally:
        logger.info("Main: Starting cleanup...")
        try:
            # Check for stop_listening and if it's a coroutine before awaiting
            if hasattr(rl_player, 'stop_listening'):
                if asyncio.iscoroutinefunction(rl_player.stop_listening):
                    await rl_player.stop_listening()
                else:
                    rl_player.stop_listening() # If it's somehow synchronous but exists
                logger.info(f"Main: RL Player {getattr(rl_player, 'username', '')} stop action performed.")

            if battle_manager.opponent and hasattr(battle_manager.opponent, 'stop_listening'):
                if asyncio.iscoroutinefunction(battle_manager.opponent.stop_listening):
                    await battle_manager.opponent.stop_listening()
                else:
                    battle_manager.opponent.stop_listening()
                logger.info(f"Main: Opponent {type(battle_manager.opponent).__name__} stop action performed.")
            logger.info("Main: Cleanup completed successfully.")
        except Exception as cleanup_err:
            logger.exception(f"Main: Error during cleanup: {cleanup_err}")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Script execution stopped by user (KeyboardInterrupt).")
    except Exception as e:
        logger.exception("An unhandled error occurred in main execution loop")
# # pokemon_ai/scripts/train.py
# import torch
# import asyncio
# import logging
# import json

# from datetime import datetime
# from pathlib import Path
# from poke_env.player.random_player import RandomPlayer
# from poke_env.ps_client.server_configuration import ServerConfiguration
# from poke_env.environment.abstract_battle import AbstractBattle

# # Updated imports for new structure
# from pokemon_ai.agents.rl_agent import TransformerRLPlayer
# from pokemon_ai.training.ppo_trainer import PokemonRLTrainer
# from pokemon_ai.processors.input_processor import GameStateInputProcessor
# from pokemon_ai.models.transformer import PokemonActionTransformer
# from pokemon_ai.config import settings
# from heuristic_bot_v2 import HeuristicBotV2

# # --- Configuration ---
# BATTLE_FORMAT = "gen9randombattle"
# LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
# LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)
# MAX_CONCURRENT_BATTLES = 6  # Number of concurrent battles to run per step

# # BATCH_SIZE is now used for n_steps and SGD minibatch size in PokemonRLTrainer
# BATCH_SIZE = 32  # Used for n_steps (rollout length) and PPO minibatch size.

# NUM_EPISODES = 1000 # Total number of training episodes/steps
# SAVE_INTERVAL = 100 # Save checkpoint every N episodes
# SELF_PLAY_THRESHOLD = 500 # Switch to self-play after this many episodes
# STEP_TIMEOUT = 600 # Max seconds to wait for a batch of battles (e.g., 10 minutes)

# # Configure logging (ensure this runs only once)
# logger = logging.getLogger(__name__)
# if not logger.hasHandlers():
#     logging.basicConfig(
#         level=logging.INFO,
#         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S"
#     )
#     LOGS_DIR = Path("logs")
#     LOGS_DIR.mkdir(exist_ok=True)
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
#     file_handler = logging.FileHandler(log_file_path, mode='a')
#     file_handler.setLevel(logging.DEBUG)
#     formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
#     file_handler.setFormatter(formatter)
#     logging.getLogger().addHandler(file_handler)


# class BattleLogger:
#     """Logs battle summaries to JSON files."""
#     def __init__(self, log_dir: Path):
#         self.log_dir = log_dir
#         self.log_dir.mkdir(parents=True, exist_ok=True)
#         self.battle_logs = {}

#     def start_battle(self, battle_tag: str):
#         pass

#     def end_battle(self, battle_tag: str, final_reward: float, winner: str, total_turns: int):
#         """Log the end of a battle and save to file."""
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         battle_log = {
#             "battle_tag": battle_tag,
#             "end_time": timestamp,
#             "final_reward": final_reward, # This is the sum of rewards from the trajectory
#             "winner": winner,
#             "total_turns": total_turns
#         }
#         log_file = self.log_dir / f"battle_{battle_tag}_{timestamp}.json"
#         try:
#             with open(log_file, 'w') as f:
#                 json.dump(battle_log, f, indent=2)
#             logger.info(f"Battle log saved to {log_file}")
#         except Exception as e:
#             logger.error(f"Failed to save battle log for {battle_tag}: {e}")


# class BattleManager:
#     """Manages the RL player and opponent setup."""
#     def __init__(self, rl_player: TransformerRLPlayer, use_heuristic: bool = True):
#         self.rl_player = rl_player
#         self.use_heuristic = use_heuristic
#         self.opponent = None
#         # Ensure LOGS_DIR is defined before BattleManager is instantiated if not global
#         # It's defined globally above, so this should be fine.
#         self.battle_logger = BattleLogger(LOGS_DIR / "battles")
#         self._setup_opponent()
#         logger.info(f"BattleManager initialized. Opponent type: {type(self.opponent).__name__}")

#     def _setup_opponent(self):
#         if self.use_heuristic:
#             self.opponent = HeuristicBotV2(
#                 battle_format=BATTLE_FORMAT,
#                 server_configuration=LOCAL_SERVER_CONFIG,
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES
#             )
#         else:
#             opponent_model = PokemonActionTransformer(
#                 d_model=settings.D_MODEL, nhead=settings.N_HEAD,
#                 num_encoder_layers=settings.NUM_ENCODER_LAYERS,
#                 dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
#                 num_base_actions=settings.NUM_BASE_ACTIONS,
#                 num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT
#             ).to(self.rl_player.device)
#             opponent_model.load_state_dict(self.rl_player.action_model.state_dict())

#             # Ensure PlayerConfiguration is correctly imported or defined if used
#             # from poke_env.player import PlayerConfiguration # Example if needed
#             # For simplicity, assuming self.rl_player.player_configuration is accessible and valid
#             opponent_player_config = None
#             if hasattr(self.rl_player, 'player_configuration') and self.rl_player.player_configuration:
#                  # Attempt to create a distinct configuration for the opponent
#                  try:
#                      # This assumes PlayerConfiguration is a class that can be instantiated.
#                      # If it's from poke_env.player.player.PlayerConfiguration:
#                      from poke_env.player import PlayerConfiguration as PokeEnvPlayerConfig
#                      opponent_player_config = PokeEnvPlayerConfig(f"{self.rl_player.username}_opponent", None)
#                  except ImportError:
#                      logger.warning("Could not import PlayerConfiguration for opponent. Opponent may use default name.")
#                  except AttributeError: # If rl_player.username is not available
#                       logger.warning("Could not get username for opponent settings. Opponent may use default name.")


#             self.opponent = TransformerRLPlayer(
#                 state_processor=self.rl_player.state_processor,
#                 action_model=opponent_model,
#                 device=self.rl_player.device,
#                 sample_actions=True,
#                 battle_format=BATTLE_FORMAT,
#                 server_configuration=LOCAL_SERVER_CONFIG,
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES,
#                 player_configuration=opponent_player_config # Pass the new config
#             )
#         logger.info(f"Opponent set up: {type(self.opponent).__name__}")

#     async def switch_to_self_play(self):
#         if not self.use_heuristic:
#              logger.info("Already in self-play mode.")
#              return

#         logger.info("Switching to self-play mode...")
#         if self.opponent and hasattr(self.opponent, 'stop_listening'):
#             try:
#                 if asyncio.iscoroutinefunction(self.opponent.stop_listening):
#                     await self.opponent.stop_listening()
#                 else:
#                     self.opponent.stop_listening()
#                 logger.info(f"Stopped opponent {type(self.opponent).__name__}")
#             except Exception as e:
#                 logger.error(f"Error stopping opponent during switch: {e}")
#         self.use_heuristic = False
#         self._setup_opponent()


# async def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logger.info(f"Using device: {device}")

#     # Initialize models and components
#     state_processor = GameStateInputProcessor(
#         d_model=settings.D_MODEL,
#         max_seq_len=settings.MAX_SEQ_LEN
#     ).to(device)

#     action_model = PokemonActionTransformer(
#         d_model=settings.D_MODEL,
#         nhead=settings.N_HEAD,
#         num_encoder_layers=settings.NUM_ENCODER_LAYERS,
#         dim_feedforward=settings.DIM_FEEDFORWARD,
#         max_seq_len=settings.MAX_SEQ_LEN,
#         num_base_actions=settings.NUM_BASE_ACTIONS,
#         num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,
#         dropout=settings.DROPOUT
#     ).to(device)

#     rl_player = TransformerRLPlayer(
#         state_processor=state_processor,
#         action_model=action_model,
#         device=device,
#         sample_actions=True,
#         battle_format=BATTLE_FORMAT,
#         server_configuration=LOCAL_SERVER_CONFIG,
#         max_concurrent_battles=MAX_CONCURRENT_BATTLES
#     )

#     trainer = PokemonRLTrainer(
#         player=rl_player,
#         learning_rate=settings.LEARNING_RATE,
#         gamma=settings.GAMMA,
#         gae_lambda=settings.GAE_LAMBDA,
#         clip_ratio=settings.CLIP_RATIO,
#         value_coef=settings.VALUE_COEF,
#         entropy_coef=settings.ENTROPY_COEF,
#         max_grad_norm=settings.MAX_GRAD_NORM,
#         win_bonus=settings.REWARD_VICTORY_FACTOR,
#         loss_penalty=-settings.REWARD_VICTORY_FACTOR,
#         device=device,
#         n_steps=BATCH_SIZE,
#         batch_size=BATCH_SIZE,
#         n_epochs=settings.PPO_EPOCHS
#     )

#     battle_manager = BattleManager(rl_player, use_heuristic=True)

#     logger.info(f"Starting training for {NUM_EPISODES} episodes...")
#     try:
#         for episode in range(NUM_EPISODES):
#             logger.info(f"--- Starting Episode {episode + 1}/{NUM_EPISODES} ---")
#             episode_start_time = asyncio.get_event_loop().time()

#             # Switch to self-play if threshold reached
#             if episode == SELF_PLAY_THRESHOLD:
#                 await battle_manager.switch_to_self_play()

#             # --- BATTLE PHASE ---
#             logger.info(f"Initiating {MAX_CONCURRENT_BATTLES} battles...")
#             try:
#                 # Start new battles
#                 await battle_manager.rl_player.battle_against(
#                     battle_manager.opponent, 
#                     n_battles=MAX_CONCURRENT_BATTLES
#                 )
#                 await asyncio.sleep(1.0)  # Brief pause to let battles initialize
#             except Exception as start_err:
#                 logger.exception(f"Failed to initiate battles for episode {episode + 1}: {start_err}")
#                 continue

#             # Track active battles
#             logger.info(f"Battle manager.rl_player.battles: {battle_manager.rl_player.battles}")
#             active_battles = set(battle_manager.rl_player.battles.keys())
#             if not active_battles:
#                 logger.warning("No battles were started. Skipping episode.")
#                 continue

#             logger.info(f"Started {len(active_battles)} battles. Waiting for completion...")
            
#             # Wait for all battles to complete
#             while active_battles:
#                 # Check for timeout
#                 if asyncio.get_event_loop().time() - episode_start_time > STEP_TIMEOUT:
#                     logger.warning(f"Episode timeout reached. {len(active_battles)} battles remaining.")
#                     break

#                 # Check for completed battles
#                 for battle_tag in list(active_battles):
#                     battle = battle_manager.rl_player.battles.get(battle_tag)
                    
#                     if battle is None:
#                         logger.warning(f"Battle {battle_tag} disappeared from tracking.")
#                         active_battles.remove(battle_tag)
#                         continue

#                     if battle.finished:
#                         logger.info(f"Battle {battle_tag} completed")
#                         active_battles.remove(battle_tag)

#                 # Brief pause to prevent busy waiting
#                 if active_battles:
#                     await asyncio.sleep(0.5)

#             # --- DATA PROCESSING PHASE ---
#             logger.info("All battles completed. Processing battle data...")
#             completed_battles = battle_manager.rl_player.battles.copy()
#             total_rewards = []
            
#             for battle_tag, battle in completed_battles.items():
#                 if not battle.finished:
#                     continue
                    
#                 try:
#                     # Process battle experience
#                     trajectory = trainer.process_battle_experience(battle)
                    
#                     if trajectory:
#                         # Add to rollout buffer
#                         trainer.rollout_buffer.add_trajectory(trajectory)
#                         total_reward = sum(trajectory.rewards)
#                         total_rewards.append(total_reward)
                        
#                         # Log battle results
#                         winner = "rl_player" if battle.won else ("opponent" if battle.lost else "draw")
#                         battle_manager.battle_logger.end_battle(
#                             battle_tag=battle_tag,
#                             final_reward=total_reward,
#                             winner=winner,
#                             total_turns=battle.turn
#                         )
                        
#                         logger.info(f"Battle {battle_tag} processed. Total reward: {total_reward:.2f}")
#                     else:
#                         logger.warning(f"No trajectory data for battle {battle_tag}")
                    
#                 except Exception as process_err:
#                     logger.exception(f"Error processing battle {battle_tag}: {process_err}")
            

#             # Log episode summary
#             if total_rewards:
#                 avg_reward = sum(total_rewards) / len(total_rewards)
#                 logger.info(f"Episode {episode + 1} completed. Average reward: {avg_reward:.2f} from {len(total_rewards)} battles")

#             # --- TRAINING PHASE ---
#             if trainer.should_update():
#                 logger.info("Starting policy update...")
#                 try:
#                     trainer.update_policy()
#                     logger.info("Policy update completed successfully")
#                 except Exception as train_err:
#                     logger.exception(f"Error during policy update: {train_err}")
#             else:
#                 logger.info(f"Not enough data for update. Buffer size: {len(trainer.rollout_buffer)}")

#             battle_manager.rl_player.battles.clear()
#             battle_manager.rl_player.battle_data.clear()
#             # Save checkpoint periodically
#             if (episode + 1) % SAVE_INTERVAL == 0:
#                 checkpoint_dir = Path("checkpoints")
#                 checkpoint_dir.mkdir(exist_ok=True)
#                 checkpoint_path = checkpoint_dir / f"model_episode_{episode + 1}.pt"
#                 trainer.save_checkpoint(str(checkpoint_path))
#                 logger.info(f"Checkpoint saved to {checkpoint_path}")

#             # Brief pause between episodes
#             await asyncio.sleep(1.0)

#     except KeyboardInterrupt:
#         logger.info("Training interrupted by user.")
#     except Exception as e:
#         logger.exception(f"An unexpected error occurred during training: {e}")
#     finally:
#         logger.info("Starting cleanup...")
#         try:
#             await battle_manager.rl_player.stop_listening()
#             if battle_manager.opponent:
#                 if asyncio.iscoroutinefunction(battle_manager.opponent.stop_listening):
#                     await battle_manager.opponent.stop_listening()
#                 else:
#                     battle_manager.opponent.stop_listening()
#             logger.info("Cleanup completed successfully")
#         except Exception as cleanup_err:
#             logger.exception(f"Error during cleanup: {cleanup_err}")

# if __name__ == "__main__":
#     LOGS_DIR = Path("logs")
#     LOGS_DIR.mkdir(exist_ok=True)

#     try:
#         asyncio.run(main())
#     except KeyboardInterrupt:
#         logger.info("Script execution stopped by user (KeyboardInterrupt).")
#     except Exception as e:
#         logger.exception("An unhandled error occurred in main execution")