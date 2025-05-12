# pokemon_ai/train.py
import torch
import asyncio
import logging
import json
from datetime import datetime
from pathlib import Path
# Removed RandomPlayer import as it's not used directly
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.environment.abstract_battle import AbstractBattle

# Assuming these modules are correctly located relative to train.py
from pokemon_ai.rl_player import TransformerRLPlayer
# Import the modified trainer and buffer type
from pokemon_ai.training import PokemonRLTrainer # RolloutBufferStorage is used internally by trainer
from pokemon_ai.input_pipeline import GameStateInputProcessor
from pokemon_ai.transformer import PokemonActionTransformer
from pokemon_ai import config
from heuristic_bot_v2 import HeuristicBotV2 # Assuming this is your opponent bot

# --- Configuration ---
BATTLE_FORMAT = "gen9randombattle"
LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)
MAX_CONCURRENT_BATTLES = 4  # Number of concurrent battles to run
# BATCH_SIZE is now minibatch size, set in Trainer init
# N_STEPS is rollout length, set in Trainer init
TOTAL_TIMESTEPS = 500000 # Example: Train for a total number of environment steps
UPDATES_PER_LOG = 10 # Log summary every N policy updates
SAVE_INTERVAL_UPDATES = 100 # Save checkpoint every N policy updates
SELF_PLAY_THRESHOLD_UPDATES = 500 # Switch to self-play after this many policy updates
STEP_TIMEOUT = 600 # Max seconds to wait for a batch of battles

# Configure logging (ensure this runs only once)
logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S"
    )
    LOGS_DIR = Path("logs")
    LOGS_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(logging.DEBUG)
    formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    file_handler.setFormatter(formatter)
    logging.getLogger().addHandler(file_handler) # Add to root logger


class BattleLogger:
    """Logs battle summaries to JSON files."""
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.battle_logs = {} # Store logs for active battles by battle_tag

    def end_battle(self, battle_tag: str, final_reward: float, winner: str, total_turns: int):
        """Log the end of a battle and save to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        battle_log = {
            "battle_tag": battle_tag,
            "end_time": timestamp,
            "final_reward": final_reward, # Note: Reward used for GAE might differ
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
    """Manages the RL player and opponent setup."""
    def __init__(self, rl_player: TransformerRLPlayer, use_heuristic: bool = True):
        self.rl_player = rl_player
        self.use_heuristic = use_heuristic
        self.opponent = None
        self.battle_logger = BattleLogger(LOGS_DIR / "battles")
        self._setup_opponent()
        logger.info(f"BattleManager initialized. Opponent type: {type(self.opponent).__name__}")

    def _setup_opponent(self):
        """Sets up the opponent based on the current training phase."""
        if self.use_heuristic:
            self.opponent = HeuristicBotV2(
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES
            )
        else:
            opponent_model = PokemonActionTransformer(
                d_model=config.D_MODEL, nhead=config.N_HEAD,
                num_encoder_layers=config.NUM_ENCODER_LAYERS,
                dim_feedforward=config.DIM_FEEDFORWARD, max_seq_len=config.MAX_SEQ_LEN,
                num_base_actions=config.NUM_BASE_ACTIONS,
                num_gimmick_choices=config.NUM_GIMMICK_CHOICES, dropout=config.DROPOUT
            ).to(self.rl_player.device)
            try:
                # Ensure weights are loaded correctly
                opponent_model.load_state_dict(self.rl_player.action_model.state_dict())
                opponent_model.eval() # Set opponent model to evaluation mode
                logger.info("Loaded current RL model weights into self-play opponent.")
            except Exception as e:
                 logger.error(f"Failed to load state dict for self-play opponent: {e}. Using initialized weights.")

            # Ensure the opponent has a different username if connecting to the same server
            opponent_username = f"{self.rl_player.username}_opponent_{datetime.now().strftime('%H%M%S')}"
            from poke_env.player import PlayerConfiguration
            opponent_player_config = PlayerConfiguration(opponent_username, None) # Add password if needed

            self.opponent = TransformerRLPlayer(
                state_processor=self.rl_player.state_processor,
                action_model=opponent_model,
                device=self.rl_player.device,
                sample_actions=True, # Self-play opponent should also sample
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES,
                player_configuration=opponent_player_config # Use unique config
            )
        logger.info(f"Opponent set up: {type(self.opponent).__name__}")

    async def switch_to_self_play(self):
        """Switches the training opponent to a copy of the RL agent."""
        if not self.use_heuristic:
             logger.info("Already in self-play mode.")
             return

        logger.info("Switching to self-play mode...")
        if self.opponent and hasattr(self.opponent, 'stop_listening'):
            try:
                if asyncio.iscoroutinefunction(self.opponent.stop_listening):
                    await self.opponent.stop_listening()
                else:
                    self.opponent.stop_listening()
                logger.info(f"Stopped opponent {type(self.opponent).__name__}")
            except Exception as e:
                logger.error(f"Error stopping opponent during switch: {e}")

        self.use_heuristic = False
        self._setup_opponent()


async def main():
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize components
    state_processor = GameStateInputProcessor(
        d_model=config.D_MODEL,
        max_seq_len=config.MAX_SEQ_LEN
    ).to(device)

    action_model = PokemonActionTransformer(
        d_model=config.D_MODEL,
        nhead=config.N_HEAD,
        num_encoder_layers=config.NUM_ENCODER_LAYERS,
        dim_feedforward=config.DIM_FEEDFORWARD,
        max_seq_len=config.MAX_SEQ_LEN,
        num_base_actions=config.NUM_BASE_ACTIONS,
        num_gimmick_choices=config.NUM_GIMMICK_CHOICES,
        dropout=config.DROPOUT
    ).to(device)

    rl_player = TransformerRLPlayer(
        state_processor=state_processor,
        action_model=action_model,
        device=device,
        sample_actions=True,
        battle_format=BATTLE_FORMAT,
        server_configuration=LOCAL_SERVER_CONFIG,
        max_concurrent_battles=MAX_CONCURRENT_BATTLES
    )

    # Create trainer with PPO parameters
    trainer = PokemonRLTrainer(
        player=rl_player,
        learning_rate=config.LEARNING_RATE,
        gamma=config.GAMMA,
        gae_lambda=config.GAE_LAMBDA,
        clip_ratio=config.CLIP_RATIO,
        value_coef=config.VALUE_COEF,
        entropy_coef=config.ENTROPY_COEF,
        max_grad_norm=config.MAX_GRAD_NORM,
        n_steps=config.N_STEPS, # Use config: rollout length
        batch_size=config.PPO_BATCH_SIZE, # Use config: minibatch size
        n_epochs=config.PPO_EPOCHS, # Use config: PPO epochs per update
        win_bonus=config.REWARD_WIN, # Use specific win/loss rewards from config
        loss_penalty=config.REWARD_LOSS, # Use specific win/loss rewards from config
        device=device
    )

    battle_manager = BattleManager(rl_player, use_heuristic=True)

    # --- Main Training Loop ---
    logger.info(f"Starting training loop. Target total steps: {TOTAL_TIMESTEPS}. Rollout length: {trainer.n_steps}")
    total_steps_collected = 0
    total_battles_completed = 0
    total_policy_updates = 0
    active_battle_tasks = set()
    pending_battles = 0 # How many battles we intend to start

    try:
        while total_steps_collected < TOTAL_TIMESTEPS:
            # --- Launch New Battles ---
            # Keep MAX_CONCURRENT_BATTLES running
            num_battles_to_start = MAX_CONCURRENT_BATTLES - len(rl_player.battles) - pending_battles
            if num_battles_to_start > 0:
                 logger.info(f"Attempting to start {num_battles_to_start} new battle(s)...")
                 pending_battles += num_battles_to_start
                 try:
                     # This should ideally return battle objects or tags immediately
                     # but poke-env's behavior might depend on version/implementation.
                     await rl_player.battle_against(battle_manager.opponent, n_battles=num_battles_to_start)
                     # Assume battles started, adjust pending count after short delay if needed
                     await asyncio.sleep(0.5) # Allow time for battles to appear in player.battles
                     # Reconcile pending count - this part is tricky without direct feedback
                     actual_started = len(rl_player.battles) - (MAX_CONCURRENT_BATTLES - num_battles_to_start)
                     pending_battles -= num_battles_to_start # Decrement by intended amount
                     # if actual_started < num_battles_to_start:
                     #     logger.warning(f"Expected {num_battles_to_start} new battles, but only detected {actual_started} active.")
                     #     # Adjust pending count if necessary (might be complex)
                 except Exception as start_err:
                     logger.exception(f"Failed to initiate {num_battles_to_start} battles: {start_err}")
                     pending_battles -= num_battles_to_start # Decrement on error too

            # --- Monitor Active Battles ---
            finished_battle_tags_in_step = []
            current_active_battles = list(rl_player.battles.items()) # Get snapshot

            if not current_active_battles and pending_battles <= 0:
                 logger.info("No active battles and no pending battles. Waiting...")
                 await asyncio.sleep(2.0) # Wait longer if nothing is happening
                 continue # Skip to next loop iteration

            for battle_tag, battle in current_active_battles:
                if battle.finished:
                    logger.info(f"Detected finished battle {battle_tag}. Processing...")
                    try:
                        # Process trajectory and add to rollout buffer
                        # The function now returns TrajectoryData or None
                        trajectory_data = trainer.process_battle_experience(battle)

                        if trajectory_data:
                            # Collect data (note: collect_rollouts takes battle obj)
                            trainer.collect_rollouts(battle) # Use original battle obj
                            steps_added = len(trajectory_data.states)
                            total_steps_collected += steps_added
                            total_battles_completed += 1
                            logger.info(f"Collected {steps_added} steps from battle {battle_tag}. Total steps: {total_steps_collected}/{TOTAL_TIMESTEPS}. Buffer size: {len(trainer.rollout_buffer)}")

                            # Log battle summary using calculated final reward if available
                            # The reward in trajectory_data is sparse (only last step)
                            winner = "rl_player" if battle.won else ("opponent" if battle.lost else "draw")
                            # You might want a different metric for logging than sparse reward
                            battle_manager.battle_logger.end_battle(
                                battle_tag=battle_tag,
                                final_reward=trajectory_data.rewards[-1] if trajectory_data.rewards else 0.0,
                                winner=winner,
                                total_turns=battle.turn
                            )
                            finished_battle_tags_in_step.append(battle_tag) # Track success

                        else:
                            logger.warning(f"Failed to process trajectory for finished battle {battle_tag}. Skipping.")
                            finished_battle_tags_in_step.append(battle_tag) # Mark as finished even if processing failed

                    except Exception as process_err:
                        logger.exception(f"Error during process_battle_experience for {battle_tag}: {process_err}")
                        finished_battle_tags_in_step.append(battle_tag) # Mark as finished on error

                    finally:
                        # Ensure battle is removed from player's tracking if finished
                        # poke-env usually handles this, but cleanup just in case
                        if battle_tag in rl_player.battles:
                           # logger.debug(f"Removing battle {battle_tag} from player's active list.")
                           # This might be handled automatically by poke-env based on server messages
                           pass


            # --- Check for Policy Update ---
            if trainer.should_update():
                logger.info(f"Rollout buffer full ({len(trainer.rollout_buffer)} >= {trainer.n_steps}). Updating policy...")
                # --- GAE Bootstrapping (Handled inside update_policy now) ---
                # No need to explicitly pass last_value here if using the simpler approach
                trainer.update_policy() # update_policy handles GAE and epochs
                total_policy_updates += 1
                logger.info(f"Policy update {total_policy_updates} finished.")

                # --- Logging and Saving ---
                if total_policy_updates % UPDATES_PER_LOG == 0:
                     # Add more detailed logging here if desired (e.g., win rate)
                     logger.info(f"Progress: Update {total_policy_updates}, Total Steps: {total_steps_collected}, Total Battles: {total_battles_completed}")

                if total_policy_updates % SAVE_INTERVAL_UPDATES == 0:
                     checkpoint_dir = Path("checkpoints")
                     checkpoint_dir.mkdir(exist_ok=True)
                     checkpoint_path = checkpoint_dir / f"model_update_{total_policy_updates}_steps_{total_steps_collected}.pt"
                     trainer.save_checkpoint(str(checkpoint_path))

                # --- Self-Play Switch Check ---
                if total_policy_updates == SELF_PLAY_THRESHOLD_UPDATES:
                     await battle_manager.switch_to_self_play()

            # --- Small delay ---
            # Only sleep if no battles were processed in this iteration to avoid busy-waiting
            if not finished_battle_tags_in_step and current_active_battles:
                 await asyncio.sleep(0.5) # Polling interval when waiting for finishes
            elif not current_active_battles and pending_battles <= 0:
                await asyncio.sleep(1.0) # Sleep longer if truly idle

        logger.info(f"Target total timesteps ({TOTAL_TIMESTEPS}) reached.")

    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
    except Exception as e:
        logger.exception(f"An unexpected error occurred during training loop: {e}")
    finally:
        logger.info("Starting cleanup...")
        # Stop players safely
        if hasattr(rl_player, 'stop_listening'):
            try:
                await rl_player.stop_listening(force=True) # Force stop if needed
                logger.info("RL Player stopped listening.")
            except Exception as e:
                logger.error(f"Error stopping RL player: {e}")
        if battle_manager.opponent and hasattr(battle_manager.opponent, 'stop_listening'):
            try:
                if asyncio.iscoroutinefunction(battle_manager.opponent.stop_listening):
                    await battle_manager.opponent.stop_listening(force=True)
                else:
                     # Assuming synchronous stop might not exist or work well here
                     logger.warning("Attempting synchronous stop for opponent - may not be effective.")
                     # battle_manager.opponent.stop_listening() # Might block or fail
                logger.info("Opponent player stopped listening.")
            except Exception as e:
                logger.error(f"Error stopping opponent player: {e}")
        logger.info("Cleanup finished.")

if __name__ == "__main__":
    LOGS_DIR = Path("logs")
    LOGS_DIR.mkdir(exist_ok=True)

    # Load config values for Trainer parameters
    # Ensure these are defined in your config.py
    config.N_STEPS = getattr(config, 'N_STEPS', 2048) # Default rollout length
    config.PPO_BATCH_SIZE = getattr(config, 'PPO_BATCH_SIZE', 64) # Default minibatch size
    config.PPO_EPOCHS = getattr(config, 'PPO_EPOCHS', 10) # Default PPO epochs
    config.REWARD_WIN = getattr(config, 'REWARD_WIN', 10.0) # Default win reward
    config.REWARD_LOSS = getattr(config, 'REWARD_LOSS', -10.0) # Default loss penalty


    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Script execution stopped by user (KeyboardInterrupt).")
    except Exception as e:
        logger.exception("An unhandled error occurred in main execution")

# import torch
# import asyncio
# import logging
# import json
# from datetime import datetime
# from pathlib import Path
# from poke_env.player.random_player import RandomPlayer
# from poke_env.ps_client.server_configuration import ServerConfiguration
# from poke_env.environment.abstract_battle import AbstractBattle

# from pokemon_ai.rl_player import TransformerRLPlayer
# from pokemon_ai.training import PokemonRLTrainer
# from pokemon_ai.input_pipeline import GameStateInputProcessor
# from pokemon_ai.transformer import PokemonActionTransformer
# from pokemon_ai import config
# from heuristic_bot_v2 import HeuristicBotV2

# # --- Configuration ---
# BATTLE_FORMAT = "gen9randombattle"
# LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
# LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)
# MAX_CONCURRENT_BATTLES = 4  # Number of concurrent battles
# BATCH_SIZE = 32  # Number of experiences to collect before updating policy

# # Configure logging
# logging.basicConfig(
#     level=logging.INFO,
#     format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
#     datefmt="%Y-%m-%d %H:%M:%S"
# )
# logger = logging.getLogger(__name__)

# # Create logs directory
# LOGS_DIR = Path("logs")
# LOGS_DIR.mkdir(exist_ok=True)

# class BattleLogger:
#     def __init__(self, log_dir: Path):
#         self.log_dir = log_dir
#         self.log_dir.mkdir(exist_ok=True)
#         self.battle_number = 0
#         self.current_battle_log = None
#         self.battle_logs = {}  # Store logs for each battle by battle_tag

#     def start_battle(self, battle_tag: str):
#         """Start logging a new battle."""
#         self.battle_number += 1
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         self.current_battle_log = {
#             "battle_tag": battle_tag,
#             "battle_number": self.battle_number,
#             "start_time": timestamp,
#             "turns": [],
#             "final_reward": None,
#             "winner": None,
#             "total_turns": 0
#         }
#         self.battle_logs[battle_tag] = self.current_battle_log

#     def log_turn(self, battle_tag: str, turn_number: int, state: dict, action: dict, reward: float):
#         """Log a single turn in the current battle."""
#         if battle_tag in self.battle_logs:
#             self.battle_logs[battle_tag]["turns"].append({
#                 "turn": turn_number,
#                 "state": state,
#                 "action": action,
#                 "reward": reward
#             })
#             self.battle_logs[battle_tag]["total_turns"] = turn_number

#     def end_battle(self, battle_tag: str, final_reward: float, winner: str):
#         """End the current battle log and save to file."""
#         if battle_tag in self.battle_logs:
#             battle_log = self.battle_logs[battle_tag]
#             battle_log["final_reward"] = final_reward
#             battle_log["winner"] = winner
#             battle_log["end_time"] = datetime.now().strftime("%Y%m%d_%H%M%S")
            
#             # Save to file
#             log_file = self.log_dir / f"battle_{battle_tag}_{battle_log['start_time']}.json"
#             with open(log_file, 'w') as f:
#                 json.dump(battle_log, f, indent=2)
            
#             # Remove from active logs
#             del self.battle_logs[battle_tag]

# class BattleManager:
#     def __init__(self, rl_player: TransformerRLPlayer, use_heuristic: bool = True):
#         self.rl_player = rl_player
#         self.use_heuristic = use_heuristic
#         self.opponent = None
#         self.battle_logger = BattleLogger(LOGS_DIR / "battles")
#         self._setup_opponent()

#     def _setup_opponent(self):
#         """Sets up the opponent based on the current training phase."""
#         if self.use_heuristic:
#             self.opponent = HeuristicBotV2(
#                 battle_format=BATTLE_FORMAT,
#                 server_configuration=LOCAL_SERVER_CONFIG,
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES
#             )
#         else:
#             # Create a copy of the RL player for self-play
#             self.opponent = TransformerRLPlayer(
#                 state_processor=self.rl_player.state_processor,
#                 action_model=self.rl_player.action_model,
#                 device=self.rl_player.device,
#                 sample_actions=True,
#                 battle_format=BATTLE_FORMAT,
#                 server_configuration=LOCAL_SERVER_CONFIG,
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES
#             )

#     async def create_new_battle(self) -> AbstractBattle:
#         """Creates a new battle between the RL player and the current opponent."""
#         try:
#             # Start a new battle and return the battle object
#             battle = await self.rl_player.battle_against(self.opponent, n_battles=1)
            
#             return battle
#         except Exception as e:
#             logger.error(f"Error creating new battle: {e}")
#             raise

#     def switch_to_self_play(self):
#         """Switches the training to self-play mode."""
#         self.use_heuristic = False
#         self._setup_opponent()
#         logger.info("Switched to self-play mode")

# async def run_battle(battle_manager: BattleManager, trainer: PokemonRLTrainer) -> float:
#     """
#     Runs ONE battle, collects experience, and returns the final reward.
#     Designed to be run concurrently.
#     """
#     task_total_reward = 0.0
#     battle = None
#     battle_tag_to_track = None

#     try:
#         logger.info(f"Task starting 1 battle against {type(battle_manager.opponent).__name__}...")
#         # Start ONE battle and get the battle object
#         battle: AbstractBattle = await battle_manager.rl_player.battle_against(
#             battle_manager.opponent,
#             n_battles=1
#         )

#         if battle is None or not hasattr(battle, 'battle_tag'):
#             logger.error("Failed to create battle for this task or battle object invalid.")
#             return 0.0 # Return zero reward if battle creation failed

#         battle_tag_to_track = battle.battle_tag
#         logger.info(f"Task managing battle: {battle_tag_to_track}")

#         processed_this_task = False # Flag to check if we processed our battle
#         max_wait_time = 300 # 5 minutes timeout
#         start_time = asyncio.get_event_loop().time()

#         # Loop while the battle is still actively tracked by the player
#         while battle_tag_to_track in battle_manager.rl_player.battles:
#             current_time = asyncio.get_event_loop().time()
#             if current_time - start_time > max_wait_time:
#                 logger.warning(f"Timeout waiting for battle {battle_tag_to_track} to complete in run_battle task.")
#                 break

#             # Get the potentially updated battle object from the shared dictionary
#             # This relies on poke-env updating the object in the .battles dict
#             current_battle_state = battle_manager.rl_player.battles.get(battle_tag_to_track)

#             if current_battle_state and current_battle_state.finished:
#                 try:
#                     logger.info(f"Processing finished battle {battle_tag_to_track}")

#                     # --- Reward Calculation ---
#                     # Using the raw _cumulative_reward is risky due to concurrency.
#                     # Ideally, reward is calculated based *only* on current_battle_state.
#                     # Using the RewardCalculator directly might be safer if it's stateless.
#                     # We need accurate fainted counts *for this battle*.
#                     # Placeholder: Use the calculator if possible, otherwise fallback (needs fix)
#                     try:
#                         # Pass dummy last fainted counts - NEEDS PROPER TRACKING PER BATTLE
#                         battle_reward = battle_manager.rl_player.reward_calculator.calculate_reward(current_battle_state, 0, 0)
#                         logger.debug(f"Calculated reward for {battle_tag_to_track}: {battle_reward:.4f}")
#                     except Exception as calc_err:
#                         logger.error(f"Error calculating reward for {battle_tag_to_track}: {calc_err}. Using player cumulative as fallback.")
#                         battle_reward = battle_manager.rl_player._cumulative_reward # Fallback - RISKY

#                     task_total_reward = battle_reward

#                     # --- Logging ---
#                     winner = "rl_player" if current_battle_state.won else "opponent" if current_battle_state.lost else "draw"
#                     battle_manager.battle_logger.end_battle(
#                         battle_tag=battle_tag_to_track,
#                         final_reward=battle_reward,
#                         winner=winner
#                     )

#                     # --- Experience Collection ---
#                     # Call the modified trainer method to *only* collect experience
#                     # This function needs review to ensure it correctly extracts data for 'current_battle_state'
#                     trainer.collect_experience_from_battle(current_battle_state)

#                     processed_this_task = True # Mark as processed for this task
#                     # No need to delete from shared dict, poke-env should handle it via server messages.
#                     # Break the loop as this task's job is done.
#                     break

#                 except Exception as e:
#                     logger.exception(f"Error processing finished battle {battle_tag_to_track} in task: {e}")
#                     processed_this_task = True # Exit loop even on error to prevent getting stuck
#                     task_total_reward = 0.0 # Penalize processing errors
#                     break # Exit loop
#             else:
#                  # Battle not finished or not found (shouldn't happen if loop condition is met), wait
#                  await asyncio.sleep(0.5) # Check less frequently

#         # After the loop (battle finished, timed out, or error)
#         if not processed_this_task:
#             # This case means the loop exited because the battle_tag disappeared
#             # from the dictionary *before* it was marked finished and processed, or timeout.
#             logger.warning(f"Battle {battle_tag_to_track} processing did not complete normally (timeout or disappeared).")
#             # Optionally try one last check on the battle object if it still exists
#             if battle and battle.finished:
#                 logger.info(f"Battle {battle_tag_to_track} was finished but processing missed in loop. Reward: {task_total_reward}")
#                 # You could attempt recovery/processing here if needed
#             else:
#                 task_total_reward = 0.0 # Return zero reward if not processed cleanly

#         # REMOVED policy update from here

#         logger.info(f"Task for {battle_tag_to_track} finished. Returning reward: {task_total_reward:.2f}")
#         return task_total_reward

#     except Exception as e:
#         logger.exception(f"Error occurred within run_battle task (Battle ID: {battle_tag_to_track}): {e}")
#         return 0.0 # Return 0 reward on unexpected task error
    
# # async def run_battle(battle_manager: BattleManager, trainer: PokemonRLTrainer) -> float:
# #     """Run battles and return the total reward."""
# #     total_reward = 0.0
# #     processed_battles = set()  # Track which battles we've already processed
    
# #     # Get current battle count before starting new battles
# #     initial_battle_count = len(battle_manager.rl_player.battles)
    
# #     # Start battles
# #     logger.info("Starting new battles...")
# #     await battle_manager.rl_player.battle_against(
# #         battle_manager.opponent,
# #         n_battles=MAX_CONCURRENT_BATTLES
# #     )
    
# #     # Wait for all battles to complete
# #     max_wait_time = 300  # 5 minutes timeout
# #     start_time = asyncio.get_event_loop().time()
    
# #     while len(battle_manager.rl_player.battles) > 0:
# #         current_time = asyncio.get_event_loop().time()
# #         if current_time - start_time > max_wait_time:
# #             logger.warning("Timeout waiting for battles to complete")
# #             break
            
# #         await asyncio.sleep(0.1)  # Small delay to prevent busy waiting
# #         logger.debug(f"Waiting for battles to complete. Current active battles: {len(battle_manager.rl_player.battles)}")
        
# #         # Process any completed battles
# #         for battle_tag, battle in list(battle_manager.rl_player.battles.items()):
# #             logger.debug(f"Checking battle {battle_tag}. Finished: {battle.finished}. Active: {battle_tag in battle_manager.rl_player.battles}")
# #             if battle.finished and battle_tag not in processed_battles:
# #                 try:
# #                     # Calculate reward for this battle
# #                     battle_reward = trainer.player._cumulative_reward
# #                     total_reward += battle_reward
                    
# #                     # Log the battle results
# #                     winner = "rl_player" if battle.won else "opponent" if battle.lost else "draw"
# #                     battle_manager.battle_logger.end_battle(
# #                         battle_tag=battle_tag,
# #                         final_reward=battle_reward,
# #                         winner=winner
# #                     )
                    
# #                     # Train on this battle
# #                     trainer.train_episode(battle)
                    
# #                     # Mark this battle as processed
# #                     processed_battles.add(battle_tag)
                    
# #                     # Remove the completed battle from tracking
# #                     if battle_tag in battle_manager.rl_player.battles:
# #                         del battle_manager.rl_player.battles[battle_tag]
# #                         logger.debug(f"Removed completed battle {battle_tag}")
# #                 except Exception as e:
# #                     logger.error(f"Error processing battle {battle_tag}: {e}")
# #                     # Try to remove the battle even if processing failed
# #                     if battle_tag in battle_manager.rl_player.battles:
# #                         del battle_manager.rl_player.battles[battle_tag]
# #                         logger.debug(f"Removed failed battle {battle_tag}")
    
# #     # Update the model after processing all battles
# #     if len(processed_battles) > 0:
# #         logger.info(f"Updating policy with {len(processed_battles)} processed battles")
# #         trainer.update_policy(batch_size=BATCH_SIZE)
# #         logger.info(f"Processed {len(processed_battles)} battles with total reward {total_reward}")
# #     else:
# #         logger.warning("No battles were processed in this run")
    
# #     return total_reward / max(1, len(processed_battles))  # Return average reward

# async def main():
#     # Set up device
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logger.info(f"Using device: {device}")

#     # Initialize components
#     state_processor = GameStateInputProcessor(
#         d_model=config.D_MODEL,
#         max_seq_len=config.MAX_SEQ_LEN
#     ).to(device)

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

#     # Create RL player
#     rl_player = TransformerRLPlayer(
#         state_processor=state_processor,
#         action_model=action_model,
#         device=device,
#         sample_actions=True,  # Sample during training
#         battle_format=BATTLE_FORMAT,
#         server_configuration=LOCAL_SERVER_CONFIG,
#         max_concurrent_battles=MAX_CONCURRENT_BATTLES
#     )

#     # Create trainer
#     trainer = PokemonRLTrainer(
#         player=rl_player,
#         learning_rate=3e-4,
#         gamma=0.99,
#         gae_lambda=0.95,
#         clip_ratio=0.2,
#         value_coef=0.5,
#         entropy_coef=0.01,
#         max_grad_norm=0.5,
#         device=device
#     )

#     # Create battle manager
#     battle_manager = BattleManager(rl_player, use_heuristic=True)

#     # Training loop
#     num_episodes = 1000
#     save_interval = 100
#     self_play_threshold = 500  # Switch to self-play after this many episodes

#     try:
#         for episode in range(num_episodes):
#             logger.info(f"Starting episode {episode + 1}/{num_episodes}")

#             if episode == self_play_threshold:
#                  # Ensure opponent player is properly stopped before switching
#                  if battle_manager.opponent:
#                      logger.info(f"Stopping opponent {type(battle_manager.opponent).__name__} for self-play switch.")
#                      await battle_manager.opponent.stop_listening() # Important!
#                  battle_manager.switch_to_self_play()
#                  logger.info("Switched to self-play mode")

#             # Run MAX_CONCURRENT_BATTLES battles concurrently using the modified run_battle
#             battle_tasks = [
#                 run_battle(battle_manager, trainer)
#                 for _ in range(MAX_CONCURRENT_BATTLES)
#             ]
#             # Wait for all battle tasks to complete and collect rewards
#             # These rewards are now per-battle rewards returned by each task
#             battle_rewards = await asyncio.gather(*battle_tasks)

#             # --- Policy Update Step ---
#             # Update the policy using experiences collected from the completed battles
#             # Ensure BATCH_SIZE is appropriate for how many steps were collected.
#             # If each run_battle adds multiple steps, BATCH_SIZE might be reached quickly.
#             # If each run_battle adds only one final step, you might need many episodes per update.
#             if len(trainer.replay_buffer) >= BATCH_SIZE:
#                  logger.info(f"Buffer size {len(trainer.replay_buffer)} >= {BATCH_SIZE}. Updating policy.")
#                  trainer.update_policy(batch_size=BATCH_SIZE)
#             else:
#                  logger.info(f"Buffer size {len(trainer.replay_buffer)} < {BATCH_SIZE}. Skipping policy update.")

#             # Log episode results
#             # Filter out potential None rewards if gather had errors, though run_battle handles errors now
#             valid_rewards = [r for r in battle_rewards if isinstance(r, (int, float))]
#             if not valid_rewards:
#                  avg_reward = 0.0
#                  logger.warning("No valid rewards collected in this episode.")
#             else:
#                  avg_reward = sum(valid_rewards) / len(valid_rewards)

#             # THIS LINE SHOULD NOW BE REACHED
#             logger.info(f"Episode {episode + 1}/{num_episodes}, Average Reward: {avg_reward:.2f} (from {len(valid_rewards)} battles)")

#             # Save checkpoint periodically
#             if (episode + 1) % save_interval == 0:
#                  # Ensure checkpoints dir exists
#                  Path("checkpoints").mkdir(exist_ok=True)
#                  checkpoint_path = f"checkpoints/model_episode_{episode + 1}.pt"
#                  trainer.save_checkpoint(checkpoint_path)
#                  logger.info(f"Saved checkpoint to {checkpoint_path}")

#     # ... (except KeyboardInterrupt, finally block - ensure opponent stop is handled) ...
#     finally:
#         logger.info("Cleaning up...")
#         # Ensure both players are stopped
#         await battle_manager.rl_player.stop_listening()
#         if battle_manager.opponent:
#              await battle_manager.opponent.stop_listening()
#         logger.info("Cleanup finished.")

# if __name__ == "__main__":
#     try:
#         asyncio.run(main())
#     except KeyboardInterrupt:
#         logger.info("Script execution stopped by user")
#     except Exception as e:
#         logger.exception("An error occurred in main execution")
