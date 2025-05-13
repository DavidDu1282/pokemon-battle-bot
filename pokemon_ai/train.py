import torch
import asyncio
import logging
import json

from datetime import datetime
from pathlib import Path
from poke_env.player.random_player import RandomPlayer
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.environment.abstract_battle import AbstractBattle

# Assuming these modules are correctly located relative to train.py
from pokemon_ai.rl_player import TransformerRLPlayer
# ReplayBuffer import is removed, PokemonRLTrainer from training.py manages RolloutBufferStorage
from pokemon_ai.training import PokemonRLTrainer
from pokemon_ai.input_pipeline import GameStateInputProcessor
from pokemon_ai.transformer import PokemonActionTransformer
from pokemon_ai import config # Assuming config.py contains necessary parameters
from heuristic_bot_v2 import HeuristicBotV2 # Assuming this is your opponent bot

# --- Configuration ---
BATTLE_FORMAT = "gen9randombattle"
LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)
MAX_CONCURRENT_BATTLES = 1  # Number of concurrent battles to run per step

# BATCH_SIZE is now used for n_steps and SGD minibatch size in PokemonRLTrainer
# Ensure config.py has PPO_EPOCHS.
# If BATCH_SIZE is meant to be different for n_steps vs SGD minibatch,
# update config.py and PokemonRLTrainer initialization accordingly.
BATCH_SIZE = 32  # Used for n_steps (rollout length) and PPO minibatch size.

NUM_EPISODES = 1000 # Total number of training episodes/steps
SAVE_INTERVAL = 100 # Save checkpoint every N episodes
SELF_PLAY_THRESHOLD = 500 # Switch to self-play after this many episodes
STEP_TIMEOUT = 600 # Max seconds to wait for a batch of battles (e.g., 10 minutes)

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
    logging.getLogger().addHandler(file_handler)


class BattleLogger:
    """Logs battle summaries to JSON files."""
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)
        self.battle_logs = {}

    def start_battle(self, battle_tag: str):
        pass

    def end_battle(self, battle_tag: str, final_reward: float, winner: str, total_turns: int):
        """Log the end of a battle and save to file."""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        battle_log = {
            "battle_tag": battle_tag,
            "end_time": timestamp,
            "final_reward": final_reward, # This is the sum of rewards from the trajectory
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
        # Ensure LOGS_DIR is defined before BattleManager is instantiated if not global
        # It's defined globally above, so this should be fine.
        self.battle_logger = BattleLogger(LOGS_DIR / "battles")
        self._setup_opponent()
        logger.info(f"BattleManager initialized. Opponent type: {type(self.opponent).__name__}")

    def _setup_opponent(self):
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
            opponent_model.load_state_dict(self.rl_player.action_model.state_dict())

            # Ensure PlayerConfiguration is correctly imported or defined if used
            # from poke_env.player import PlayerConfiguration # Example if needed
            # For simplicity, assuming self.rl_player.player_configuration is accessible and valid
            opponent_player_config = None
            if hasattr(self.rl_player, 'player_configuration') and self.rl_player.player_configuration:
                 # Attempt to create a distinct configuration for the opponent
                 try:
                     # This assumes PlayerConfiguration is a class that can be instantiated.
                     # If it's from poke_env.player.player.PlayerConfiguration:
                     from poke_env.player import PlayerConfiguration as PokeEnvPlayerConfig
                     opponent_player_config = PokeEnvPlayerConfig(f"{self.rl_player.username}_opponent", None)
                 except ImportError:
                     logger.warning("Could not import PlayerConfiguration for opponent. Opponent may use default name.")
                 except AttributeError: # If rl_player.username is not available
                      logger.warning("Could not get username for opponent config. Opponent may use default name.")


            self.opponent = TransformerRLPlayer(
                state_processor=self.rl_player.state_processor,
                action_model=opponent_model,
                device=self.rl_player.device,
                sample_actions=True,
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES,
                player_configuration=opponent_player_config # Pass the new config
            )
        logger.info(f"Opponent set up: {type(self.opponent).__name__}")

    async def switch_to_self_play(self):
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    # Initialize models and components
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

    trainer = PokemonRLTrainer(
        player=rl_player,
        learning_rate=config.LEARNING_RATE,
        gamma=config.GAMMA,
        gae_lambda=config.GAE_LAMBDA,
        clip_ratio=config.CLIP_RATIO,
        value_coef=config.VALUE_COEF,
        entropy_coef=config.ENTROPY_COEF,
        max_grad_norm=config.MAX_GRAD_NORM,
        win_bonus=config.REWARD_VICTORY_FACTOR,
        loss_penalty=-config.REWARD_VICTORY_FACTOR,
        device=device,
        n_steps=BATCH_SIZE,
        batch_size=BATCH_SIZE,
        n_epochs=config.PPO_EPOCHS
    )

    battle_manager = BattleManager(rl_player, use_heuristic=True)

    logger.info(f"Starting training for {NUM_EPISODES} episodes...")
    try:
        for episode in range(NUM_EPISODES):
            logger.info(f"--- Starting Episode {episode + 1}/{NUM_EPISODES} ---")
            episode_start_time = asyncio.get_event_loop().time()

            # Switch to self-play if threshold reached
            if episode == SELF_PLAY_THRESHOLD:
                await battle_manager.switch_to_self_play()

            # --- BATTLE PHASE ---
            logger.info(f"Initiating {MAX_CONCURRENT_BATTLES} battles...")
            try:
                # Start new battles
                await battle_manager.rl_player.battle_against(
                    battle_manager.opponent, 
                    n_battles=MAX_CONCURRENT_BATTLES
                )
                await asyncio.sleep(1.0)  # Brief pause to let battles initialize
            except Exception as start_err:
                logger.exception(f"Failed to initiate battles for episode {episode + 1}: {start_err}")
                continue

            # Track active battles
            logger.info(f"Battle manager.rl_player.battles: {battle_manager.rl_player.battles}")
            active_battles = set(battle_manager.rl_player.battles.keys())
            if not active_battles:
                logger.warning("No battles were started. Skipping episode.")
                continue

            logger.info(f"Started {len(active_battles)} battles. Waiting for completion...")
            
            # Wait for all battles to complete
            while active_battles:
                # Check for timeout
                if asyncio.get_event_loop().time() - episode_start_time > STEP_TIMEOUT:
                    logger.warning(f"Episode timeout reached. {len(active_battles)} battles remaining.")
                    break

                # Check for completed battles
                for battle_tag in list(active_battles):
                    battle = battle_manager.rl_player.battles.get(battle_tag)
                    
                    if battle is None:
                        logger.warning(f"Battle {battle_tag} disappeared from tracking.")
                        active_battles.remove(battle_tag)
                        continue

                    if battle.finished:
                        logger.info(f"Battle {battle_tag} completed")
                        active_battles.remove(battle_tag)

                # Brief pause to prevent busy waiting
                if active_battles:
                    await asyncio.sleep(0.5)

            # --- DATA PROCESSING PHASE ---
            logger.info("All battles completed. Processing battle data...")
            completed_battles = battle_manager.rl_player.battles.copy()
            total_rewards = []
            
            for battle_tag, battle in completed_battles.items():
                if not battle.finished:
                    continue
                    
                try:
                    # Process battle experience
                    trajectory = trainer.process_battle_experience(battle)
                    
                    if trajectory:
                        # Add to rollout buffer
                        trainer.rollout_buffer.add_trajectory(trajectory)
                        total_reward = sum(trajectory.rewards)
                        total_rewards.append(total_reward)
                        
                        # Log battle results
                        winner = "rl_player" if battle.won else ("opponent" if battle.lost else "draw")
                        battle_manager.battle_logger.end_battle(
                            battle_tag=battle_tag,
                            final_reward=total_reward,
                            winner=winner,
                            total_turns=battle.turn
                        )
                        
                        logger.info(f"Battle {battle_tag} processed. Total reward: {total_reward:.2f}")
                    else:
                        logger.warning(f"No trajectory data for battle {battle_tag}")
                    
                except Exception as process_err:
                    logger.exception(f"Error processing battle {battle_tag}: {process_err}")
            

            # Log episode summary
            if total_rewards:
                avg_reward = sum(total_rewards) / len(total_rewards)
                logger.info(f"Episode {episode + 1} completed. Average reward: {avg_reward:.2f} from {len(total_rewards)} battles")

            # --- TRAINING PHASE ---
            if trainer.should_update():
                logger.info("Starting policy update...")
                try:
                    trainer.update_policy()
                    logger.info("Policy update completed successfully")
                except Exception as train_err:
                    logger.exception(f"Error during policy update: {train_err}")
            else:
                logger.info(f"Not enough data for update. Buffer size: {len(trainer.rollout_buffer)}")

            battle_manager.rl_player.battles.clear()
            battle_manager.rl_player.battle_data.clear()
            # Save checkpoint periodically
            if (episode + 1) % SAVE_INTERVAL == 0:
                checkpoint_dir = Path("checkpoints")
                checkpoint_dir.mkdir(exist_ok=True)
                checkpoint_path = checkpoint_dir / f"model_episode_{episode + 1}.pt"
                trainer.save_checkpoint(str(checkpoint_path))
                logger.info(f"Checkpoint saved to {checkpoint_path}")

            # Brief pause between episodes
            await asyncio.sleep(1.0)

    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
    except Exception as e:
        logger.exception(f"An unexpected error occurred during training: {e}")
    finally:
        logger.info("Starting cleanup...")
        try:
            await battle_manager.rl_player.stop_listening()
            if battle_manager.opponent:
                if asyncio.iscoroutinefunction(battle_manager.opponent.stop_listening):
                    await battle_manager.opponent.stop_listening()
                else:
                    battle_manager.opponent.stop_listening()
            logger.info("Cleanup completed successfully")
        except Exception as cleanup_err:
            logger.exception(f"Error during cleanup: {cleanup_err}")

if __name__ == "__main__":
    LOGS_DIR = Path("logs")
    LOGS_DIR.mkdir(exist_ok=True)

    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Script execution stopped by user (KeyboardInterrupt).")
    except Exception as e:
        logger.exception("An unhandled error occurred in main execution")