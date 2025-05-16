# pokemon_ai/scripts/train.py
import torch
import asyncio
import logging
import json
import numpy as np
import copy 
import glob # For finding snapshot files

from datetime import datetime
from pathlib import Path
from poke_env.player.random_player import RandomPlayer
from poke_env.player.player import Player
from poke_env.ps_client.account_configuration import AccountConfiguration
from poke_env.ps_client.server_configuration import ServerConfiguration
from poke_env.environment.abstract_battle import AbstractBattle

from pokemon_ai.agents.rl_agent import TransformerRLPlayer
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

NUM_EPISODES = 10000 
SAVE_INTERVAL = 500
STEP_TIMEOUT = 600

WIN_PERCENTAGE_THRESHOLD = 0.70 
EPISODES_PER_TIER_EVAL = 100 
REBASE_WIN_RATE_THRESHOLD = 0.30 

STAGE_RANDOM = "stage_random_player"
STAGE_SELF_PLAY_PREFIX = "stage_self_play_iteration_" 
STAGE_HEURISTIC = "stage_heuristic_player_v2"
MAX_SELF_PLAY_ITERATIONS = 10 
MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT = 14 
POKEMON_SHOWDOWN_USERNAME_MAX_LEN = 18

LOGS_DIR = Path("logs")
CHECKPOINT_DIR = Path("checkpoints")
SNAPSHOT_DIR = CHECKPOINT_DIR / "self_play_snapshots"

LOGS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True) 

logger = logging.getLogger(__name__)
if not logger.hasHandlers() and not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
        handlers=[logging.StreamHandler()] 
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(logging.DEBUG) 
    file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
    file_handler.setFormatter(file_formatter)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger('websockets').setLevel(logging.WARNING)
    logger.info("Root logging configured. Console: INFO (default), File: DEBUG.")


class BattleLogger:
    def __init__(self, log_dir: Path):
        self.log_dir = log_dir
        self.log_dir.mkdir(parents=True, exist_ok=True)

    def end_battle(self, battle_tag: str, final_reward: float, winner: str, total_turns: int):
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        battle_log = {
            "battle_tag": battle_tag, "end_time": timestamp,
            "final_reward": final_reward, "winner": winner, "total_turns": total_turns
        }
        log_file = self.log_dir / f"battle_{battle_tag}_{timestamp}.json"
        try:
            with open(log_file, 'w') as f: json.dump(battle_log, f, indent=2)
        except Exception as e:
            logger.error(f"Failed to save battle log for {battle_tag}: {e}")


class BattleManager:
    def __init__(self, rl_player_main_agent: TransformerRLPlayer, 
                 initial_stage_id: str = STAGE_RANDOM, 
                 initial_self_play_iteration: int = 0): # Added initial_self_play_iteration
        self.rl_player_main_agent = rl_player_main_agent 
        self.opponent_player: Player | None = None
        self.current_stage_id = initial_stage_id
        self.self_play_iteration_count = initial_self_play_iteration # Use initial value
        self.battle_logger = BattleLogger(LOGS_DIR / "battle_records")
        
        self._setup_opponent_for_stage() 
        logger.info(f"BattleManager initialized. Initial stage: {self.current_stage_id} (Self-play iter: {self.self_play_iteration_count}), Opponent: {type(self.opponent_player).__name__}")

    def _get_snapshot_path(self, iteration: int) -> Path:
        return SNAPSHOT_DIR / f"self_play_snapshot_{iteration}.pt"

    def _save_rl_player_snapshot(self, iteration: int):
        snapshot_path = self._get_snapshot_path(iteration)
        logger.info(f"Saving RL player model snapshot for self-play iteration {iteration} to {snapshot_path}")
        torch.save(self.rl_player_main_agent.action_model.state_dict(), snapshot_path)

    def _load_opponent_model_from_snapshot(self, iteration: int, opponent_model_architecture: torch.nn.Module):
        snapshot_path = self._get_snapshot_path(iteration)
        if snapshot_path.exists():
            logger.info(f"Loading opponent model from snapshot: {snapshot_path}")
            opponent_model_architecture.load_state_dict(torch.load(snapshot_path, map_location=self.rl_player_main_agent.device))
            return True
        else:
            logger.error(f"Snapshot file not found for iteration {iteration}: {snapshot_path}")
            return False

    def _setup_opponent_for_stage(self): 
        logger.info(f"BattleManager: Configuring opponent for stage: {self.current_stage_id} (Self-play iter count: {self.self_play_iteration_count})")
        
        base_username_for_opponent = getattr(self.rl_player_main_agent, 'username', "RLAgent")
        if base_username_for_opponent is None: 
            base_username_for_opponent = "RLAgent"
        
        if len(base_username_for_opponent) > MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT:
            base_username_for_opponent = base_username_for_opponent[:MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT]
            logger.warning(f"RL Player username truncated to '{base_username_for_opponent}' for snapshot opponent naming.")

        if self.current_stage_id == STAGE_RANDOM:
            self.opponent_player = RandomPlayer(
                battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES, 
                log_level=logging.WARNING 
            )
        elif self.current_stage_id == STAGE_HEURISTIC:
            self.opponent_player = HeuristicBotV2(
                battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG,
                max_concurrent_battles=MAX_CONCURRENT_BATTLES,
                log_level=logging.WARNING 
            )
        elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
            # The opponent is the snapshot corresponding to the current self_play_iteration_count
            snapshot_iteration_to_load = self.self_play_iteration_count 
            
            opponent_model_arch = PokemonActionTransformer( 
                d_model=settings.D_MODEL, nhead=settings.N_HEAD,
                num_encoder_layers=settings.NUM_ENCODER_LAYERS,
                dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
                num_base_actions=settings.NUM_BASE_ACTIONS,
                num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT
            ).to(self.rl_player_main_agent.device)

            if not self._load_opponent_model_from_snapshot(snapshot_iteration_to_load, opponent_model_arch):
                logger.error(f"Critical: Failed to load snapshot {snapshot_iteration_to_load} for self-play opponent. Fallback to RandomPlayer.")
                self.current_stage_id = STAGE_RANDOM 
                self.self_play_iteration_count = 0 # Reset iteration if snapshot load failed
                self._setup_opponent_for_stage() 
                return

            opponent_username = f"{base_username_for_opponent}_s{snapshot_iteration_to_load}"
            if len(opponent_username) > POKEMON_SHOWDOWN_USERNAME_MAX_LEN:
                opponent_username = opponent_username[:POKEMON_SHOWDOWN_USERNAME_MAX_LEN] 
                logger.warning(f"Generated opponent username '{opponent_username}' was further truncated.")
            
            opponent_account_cfg = AccountConfiguration(
                username=opponent_username, password=None 
            )
            
            self.opponent_player = TransformerRLPlayer(
                state_processor=copy.deepcopy(self.rl_player_main_agent.state_processor), 
                action_model=opponent_model_arch, 
                device=self.rl_player_main_agent.device,
                sample_actions=True, 
                track_battle_history=False,
                battle_format=BATTLE_FORMAT,
                server_configuration=LOCAL_SERVER_CONFIG, 
                max_concurrent_battles=MAX_CONCURRENT_BATTLES,
                account_configuration=opponent_account_cfg, 
                log_level=logging.WARNING 
            )
        else:
            logger.error(f"Unknown stage ID: {self.current_stage_id}. Defaulting to RandomPlayer.")
            self.current_stage_id = STAGE_RANDOM
            self.self_play_iteration_count = 0
            self._setup_opponent_for_stage() 
            return
        
        opponent_type_name = type(self.opponent_player).__name__
        if self.opponent_player and hasattr(self.opponent_player, 'logger'):
             self.opponent_player.logger.setLevel(logging.WARNING) 
        logger.info(f"BattleManager: Opponent for stage '{self.current_stage_id}' set to {opponent_type_name}")

    async def advance_stage_if_ready(self, current_win_rate: float) -> tuple[bool, bool]: 
        stage_advanced_flag = False 
        stats_should_be_reset = False 

        current_opponent_name_for_log = type(self.opponent_player).__name__ if self.opponent_player else "None"
        
        if current_win_rate < WIN_PERCENTAGE_THRESHOLD:
            return False, False 

        logger.info(f"BattleManager: Win rate {current_win_rate:.2%} met! Attempting to advance from stage {self.current_stage_id}.")

        if self.opponent_player and hasattr(self.opponent_player, 'stop_listening'):
            logger.info(f"BattleManager: Stopping current opponent {current_opponent_name_for_log}...")
            try:
                await self.opponent_player.stop_listening(force=True)
                logger.info(f"BattleManager: Stopped opponent {current_opponent_name_for_log}.")
            except Exception as e:
                logger.error(f"BattleManager: Error stopping opponent {current_opponent_name_for_log}: {e}")
        self.opponent_player = None

        next_stage_id = ""
        if self.current_stage_id == STAGE_RANDOM:
            # Agent beat RandomPlayer. Save agent as snapshot_0. Next opponent is snapshot_0.
            self._save_rl_player_snapshot(iteration=0) 
            self.self_play_iteration_count = 0 # Opponent will be snapshot 0
            next_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"
            stage_advanced_flag = True
        elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
            # Agent beat snapshot_k (where k is current self_play_iteration_count).
            # Save current agent as snapshot_{k+1}.
            next_snapshot_to_save = self.self_play_iteration_count + 1
            self._save_rl_player_snapshot(iteration=next_snapshot_to_save)
            
            # Next opponent will be snapshot_{k+1}.
            self.self_play_iteration_count += 1 
            
            if self.self_play_iteration_count < MAX_SELF_PLAY_ITERATIONS:
                next_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"
            else: 
                next_stage_id = STAGE_HEURISTIC
            stage_advanced_flag = True
        elif self.current_stage_id == STAGE_HEURISTIC:
            logger.info("BattleManager: Win rate met against Heuristic. Refreshing Heuristic opponent.")
            next_stage_id = STAGE_HEURISTIC 
            stage_advanced_flag = False # Not a new stage, but a refresh
            stats_should_be_reset = True 
        else:
            logger.error(f"BattleManager: Unknown current stage {self.current_stage_id} during advancement logic.")
            return False, False

        if next_stage_id: 
            self.current_stage_id = next_stage_id
            self._setup_opponent_for_stage()
            if self.opponent_player:
                await asyncio.sleep(0.5) 
                if stage_advanced_flag: 
                     logger.info(f"BattleManager: Switched to stage {self.current_stage_id}. New opponent: {type(self.opponent_player).__name__}.")
                stats_should_be_reset = True 
            else: 
                logger.error(f"BattleManager: Failed to setup opponent for stage {self.current_stage_id}")
                return False, False 
        
        return stage_advanced_flag, stats_should_be_reset

def find_latest_snapshot_iteration() -> int:
    """Scans SNAPSHOT_DIR for the highest numbered snapshot and returns its iteration number."""
    latest_iter = -1
    try:
        snapshot_files = glob.glob(str(SNAPSHOT_DIR / "self_play_snapshot_*.pt"))
        if not snapshot_files:
            return -1
        
        for f_path_str in snapshot_files:
            f_path = Path(f_path_str)
            try:
                # Extract number: self_play_snapshot_(\d+).pt
                iter_num_str = f_path.stem.split('_')[-1]
                iter_num = int(iter_num_str)
                if iter_num > latest_iter:
                    latest_iter = iter_num
            except (ValueError, IndexError) as e:
                logger.warning(f"Could not parse iteration number from snapshot file: {f_path.name} ({e})")
        
        if latest_iter > -1:
            logger.info(f"Found latest self-play snapshot: iteration {latest_iter}")
        else:
            logger.info("No valid self-play snapshots found.")
            
    except Exception as e:
        logger.error(f"Error scanning for snapshots in {SNAPSHOT_DIR}: {e}")
        return -1
        
    return latest_iter

async def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Main: Using device: {device}")

    state_processor = GameStateInputProcessor(d_model=settings.D_MODEL, max_seq_len=settings.MAX_SEQ_LEN).to(device)
    action_model = PokemonActionTransformer(
        d_model=settings.D_MODEL, nhead=settings.N_HEAD, num_encoder_layers=settings.NUM_ENCODER_LAYERS,
        dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
        num_base_actions=settings.NUM_BASE_ACTIONS, num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,
        dropout=settings.DROPOUT
    ).to(device)

    rl_player_agent = TransformerRLPlayer(
        state_processor=state_processor, action_model=action_model, device=device,
        sample_actions=True, battle_format=BATTLE_FORMAT,
        server_configuration=LOCAL_SERVER_CONFIG, max_concurrent_battles=MAX_CONCURRENT_BATTLES,
        log_level=logging.INFO 
    )

    # --- Resume Logic ---
    initial_stage_id_for_bm = STAGE_RANDOM
    initial_self_play_iter_for_bm = 0
    
    latest_snapshot_iter = find_latest_snapshot_iteration()

    if latest_snapshot_iter >= 0:
        snapshot_to_load_path = SNAPSHOT_DIR / f"self_play_snapshot_{latest_snapshot_iter}.pt"
        if snapshot_to_load_path.exists():
            logger.info(f"Main: Resuming. Loading RL agent model from latest snapshot: {snapshot_to_load_path}")
            try:
                rl_player_agent.action_model.load_state_dict(
                    torch.load(snapshot_to_load_path, map_location=device)
                )
                rl_player_agent.action_model.to(device)
                logger.info(f"Main: RL agent model loaded from snapshot iteration {latest_snapshot_iter}.")
                
                # Start playing against this loaded snapshot
                initial_stage_id_for_bm = f"{STAGE_SELF_PLAY_PREFIX}{latest_snapshot_iter}"
                initial_self_play_iter_for_bm = latest_snapshot_iter
                logger.info(f"Main: Setting initial stage to '{initial_stage_id_for_bm}' based on loaded snapshot.")

            except Exception as e:
                logger.error(f"Main: Failed to load RL agent model from snapshot {snapshot_to_load_path}: {e}. Starting fresh.")
                # Fallback to starting fresh if loading fails
                initial_stage_id_for_bm = STAGE_RANDOM
                initial_self_play_iter_for_bm = 0
        else:
            logger.info(f"Main: Snapshot file for iteration {latest_snapshot_iter} not found, though database suggested it. Starting fresh.")
            initial_stage_id_for_bm = STAGE_RANDOM
            initial_self_play_iter_for_bm = 0
    else:
        logger.info("Main: No previous self-play snapshots found. Starting training from scratch with RandomPlayer.")
        # initial_stage_id_for_bm and initial_self_play_iter_for_bm are already STAGE_RANDOM and 0

    logger.info(f"Main: RL Player {type(rl_player_agent).__name__} created/loaded. Allowing time for connection...")
    await asyncio.sleep(0.75) 
    username_log = getattr(rl_player_agent, 'username', 'Not set/Default')
    logger.info(f"Main: RL Player username: {username_log}.")

    trainer = PokemonRLTrainer(
        player=rl_player_agent, learning_rate=settings.LEARNING_RATE, gamma=settings.GAMMA,
        gae_lambda=settings.GAE_LAMBDA, clip_ratio=settings.CLIP_RATIO,
        value_coef=settings.VALUE_COEF, entropy_coef=settings.ENTROPY_COEF,
        max_grad_norm=settings.MAX_GRAD_NORM, win_bonus=settings.REWARD_VICTORY_FACTOR,
        loss_penalty=-settings.REWARD_VICTORY_FACTOR, device=device,
        n_steps=BATCH_SIZE, batch_size=BATCH_SIZE, n_epochs=settings.PPO_EPOCHS
    )

    battle_manager = BattleManager(
        rl_player_agent, 
        initial_stage_id=initial_stage_id_for_bm,
        initial_self_play_iteration=initial_self_play_iter_for_bm
    )

    wins_current_stage_eval = 0
    battles_current_stage_eval = 0

    logger.info(f"Main: Starting training for {NUM_EPISODES} training steps...")
    try:
        for training_step in range(NUM_EPISODES):
            current_stage_log = battle_manager.current_stage_id
            opponent_type_log = type(battle_manager.opponent_player).__name__ if battle_manager.opponent_player else "None"
            logger.info(f"--- Training Step {training_step + 1}/{NUM_EPISODES} (Current Stage: {current_stage_log}, Opponent: {opponent_type_log}) ---")
            step_start_time = asyncio.get_event_loop().time()

            # Evaluation and Stage Progression/Rebase Logic
            if (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0):
                stats_were_reset_this_eval = False
                if battles_current_stage_eval > 0:
                    win_rate = wins_current_stage_eval / battles_current_stage_eval
                    logger.info(f"Main: Stage Evaluation (after {battles_current_stage_eval} battles this period): "
                                f"Win rate vs {opponent_type_log} (Stage: {current_stage_log}) is {win_rate:.2%}.")

                    action_taken_this_eval_period = False 

                    if battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
                        if win_rate < REBASE_WIN_RATE_THRESHOLD:
                            logger.warning(
                                f"Main: Win rate {win_rate:.2%} against snapshot "
                                f"{battle_manager.self_play_iteration_count} is < {REBASE_WIN_RATE_THRESHOLD:.0%}. "
                                f"Rebasing RL agent."
                            )
                            snapshot_path_for_rebase = battle_manager._get_snapshot_path(
                                battle_manager.self_play_iteration_count
                            )
                            if snapshot_path_for_rebase.exists():
                                logger.info(f"Main: Loading weights from {snapshot_path_for_rebase} into RL agent.")
                                battle_manager.rl_player_main_agent.action_model.load_state_dict(
                                    torch.load(snapshot_path_for_rebase, map_location=trainer.device)
                                )
                                battle_manager.rl_player_main_agent.action_model.to(trainer.device).train()
                                
                                logger.critical("Optimizer state should ideally be reset after rebasing. "
                                                "Consider: trainer.optimizer = torch.optim.Adam(...)")
                                stats_were_reset_this_eval = True
                                action_taken_this_eval_period = True
                                logger.info("Main: RL Agent rebased from snapshot.")
                            else:
                                logger.error(f"Main: Rebase failed. Snapshot {snapshot_path_for_rebase} not found!")
                        
                        elif win_rate >= WIN_PERCENTAGE_THRESHOLD:
                            _, stats_reset_after_advance = await battle_manager.advance_stage_if_ready(win_rate)
                            if stats_reset_after_advance: stats_were_reset_this_eval = True
                            action_taken_this_eval_period = True # advance_stage_if_ready was called
                    
                    elif battle_manager.current_stage_id == STAGE_RANDOM or battle_manager.current_stage_id == STAGE_HEURISTIC:
                        if win_rate >= WIN_PERCENTAGE_THRESHOLD:
                            _, stats_reset_after_advance = await battle_manager.advance_stage_if_ready(win_rate)
                            if stats_reset_after_advance: stats_were_reset_this_eval = True
                            action_taken_this_eval_period = True
                    
                    if not action_taken_this_eval_period: # Win rate between rebase and advance, or no action for other stages
                         logger.info(f"Main: Win rate {win_rate:.2%} is between rebase and advance thresholds, or no action for current stage. Continuing.")


                else: 
                    logger.info("Main: Stage evaluation: No battles in this period.")
                
                # Reset stats if they weren't reset by rebase/advance, or if no battles were played in period
                if stats_were_reset_this_eval or battles_current_stage_eval == 0 :
                    logger.info("Main: Evaluation stats for current stage are being reset.")
                    wins_current_stage_eval = 0
                    battles_current_stage_eval = 0
                elif (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0) and not stats_were_reset_this_eval :
                    # This means it's an eval point, battles were played, but no advance/rebase occurred
                    logger.info("Main: End of eval period, no advancement or rebase. Resetting stats for next period.")
                    wins_current_stage_eval = 0
                    battles_current_stage_eval = 0


            if not battle_manager.opponent_player:
                logger.error("Main: CRITICAL - No opponent set. Skipping step."); await asyncio.sleep(5); continue
            
            # ... (Battle execution, Data Processing, Training, Checkpointing - same as before) ...
            # --- BATTLE PHASE ---
            logger.info(f"Main: Initiating {MAX_CONCURRENT_BATTLES} battles against {type(battle_manager.opponent_player).__name__}...")
            try:
                await rl_player_agent.battle_against(battle_manager.opponent_player, n_battles=MAX_CONCURRENT_BATTLES)
                await asyncio.sleep(1.0)
            except Exception as e:
                logger.exception(f"Main: Failed to initiate battles: {e}"); continue

            active_battles = set(rl_player_agent.battles.keys())
            if not active_battles: logger.warning("Main: No battles started.")
            else:
                logger.info(f"Main: Started {len(active_battles)} battles. Waiting for completion...")
                battles_finished_this_loop = 0
                while active_battles:
                    if asyncio.get_event_loop().time() - step_start_time > STEP_TIMEOUT:
                        logger.warning(f"Main: Battle phase timeout. {len(active_battles)} battles remaining."); active_battles.clear(); break
                    for battle_tag in list(active_battles):
                        battle = rl_player_agent.battles.get(battle_tag)
                        if not battle: active_battles.discard(battle_tag); continue
                        if battle.finished:
                            active_battles.discard(battle_tag); battles_finished_this_loop += 1
                            battles_current_stage_eval += 1
                            if battle.won: wins_current_stage_eval += 1
                    if active_battles: await asyncio.sleep(0.5)
                logger.info(f"Main: {battles_finished_this_loop} battles finished this step's loop.")

            # --- DATA PROCESSING PHASE ---
            logger.info("Main: Processing battle data...")
            completed_battles_snapshot = rl_player_agent.battles.copy()
            total_rewards_for_step, trajectories_processed_in_step = [], 0
            for battle_tag, battle_obj in completed_battles_snapshot.items():
                if not battle_obj.finished: continue
                try:
                    trajectory = trainer.process_battle_experience(battle_obj)
                    if trajectory:
                        trainer.rollout_buffer.add_trajectory(trajectory)
                        total_reward_for_battle = sum(trajectory.rewards)
                        total_rewards_for_step.append(total_reward_for_battle)
                        trajectories_processed_in_step += 1
                        winner = "rl_player" if battle_obj.won else ("opponent" if battle_obj.lost else "draw")
                        battle_manager.battle_logger.end_battle(battle_tag, total_reward_for_battle, winner, battle_obj.turn)
                except Exception as err: logger.exception(f"Main: Error processing battle {battle_tag}: {err}")
            
            if trajectories_processed_in_step > 0:
                logger.info(f"Main: Step {training_step+1} Summary: Avg reward {sum(total_rewards_for_step)/trajectories_processed_in_step:.2f} from {trajectories_processed_in_step} trajectories.")
            else: logger.info(f"Main: Step {training_step+1}: No trajectories processed for this step from completed battles.")


            # --- TRAINING PHASE ---
            if trainer.should_update():
                logger.info(f"Main: Updating policy (Buffer: {len(trainer.rollout_buffer)})...")
                try:
                    trainer.update_policy()
                    logger.info("Main: Policy update completed.")
                    # If policy updated while against heuristic or *final* self-play snapshot, refresh that opponent
                    if battle_manager.current_stage_id == STAGE_HEURISTIC or \
                       (battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX) and \
                        battle_manager.self_play_iteration_count == MAX_SELF_PLAY_ITERATIONS -1): 
                        logger.info(f"Main: Policy updated against final curriculum stage opponent ({battle_manager.current_stage_id}). Refreshing opponent instance.")
                        # Call advance_stage_if_ready with a high win rate to trigger re-setup of the current (final) stage opponent
                        # This ensures the heuristic bot is a fresh instance, or the final snapshot player is re-instantiated.
                        # It won't advance *beyond* the final stage.
                        await battle_manager.advance_stage_if_ready(1.0) 
                except Exception as err: logger.exception(f"Main: Error during policy update: {err}")
            else: logger.info(f"Main: Not enough data for update (Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps})")

            rl_player_agent.battles.clear() 
            if hasattr(rl_player_agent, 'battle_data'): rl_player_agent.battle_data.clear() 

            if (training_step + 1) % SAVE_INTERVAL == 0:
                main_chk_path = CHECKPOINT_DIR / f"rl_agent_step_{training_step + 1}.pt"
                trainer.save_checkpoint(str(main_chk_path)); logger.info(f"Main: RL Agent Checkpoint: {main_chk_path}")
            await asyncio.sleep(0.1) 

    except KeyboardInterrupt: logger.info("Main: Training interrupted.")
    except Exception as e: logger.exception(f"Main: An unexpected error: {e}")
    finally:
        logger.info("Main: Starting cleanup...")
        try:
            # Safely stop players
            async def safe_stop_player(player, player_name_desc):
                if player and hasattr(player, 'stop_listening'):
                    stop_func = player.stop_listening
                    logger.info(f"Main: Attempting to stop {player_name_desc}...")
                    if asyncio.iscoroutinefunction(stop_func): await stop_func(force=True)
                    else: stop_func(force=True)
                    logger.info(f"Main: {player_name_desc} stop action performed.")
            
            await safe_stop_player(rl_player_agent, f"RL Player {getattr(rl_player_agent, 'username', '')}")
            await safe_stop_player(battle_manager.opponent_player, f"Opponent {type(battle_manager.opponent_player).__name__ if battle_manager.opponent_player else 'N/A'}")
            
            logger.info("Main: Cleanup completed.")
        except Exception as err: logger.exception(f"Main: Error during cleanup: {err}")

if __name__ == "__main__":
    LOGS_DIR.mkdir(exist_ok=True) 
    try:
        asyncio.run(main())
    except KeyboardInterrupt: logger.info("Script stopped by user.")
    except Exception as e: logger.exception("Unhandled error in __main__ execution")
# # pokemon_ai/scripts/train.py
# import torch
# import asyncio
# import logging
# import json
# import numpy as np
# import copy 

# from datetime import datetime
# from pathlib import Path
# from poke_env.player.random_player import RandomPlayer
# from poke_env.player.player import Player
# # Correctly import AccountConfiguration for setting player identity
# from poke_env.ps_client.account_configuration import AccountConfiguration 
# from poke_env.ps_client.server_configuration import ServerConfiguration
# from poke_env.environment.abstract_battle import AbstractBattle

# from pokemon_ai.agents.rl_agent import TransformerRLPlayer # User's custom agent
# from pokemon_ai.training.ppo_trainer import PokemonRLTrainer
# from pokemon_ai.processors.input_processor import GameStateInputProcessor
# from pokemon_ai.models.transformer import PokemonActionTransformer
# from pokemon_ai.config import settings
# from heuristic_bot_v2 import HeuristicBotV2

# # --- Configuration ---
# BATTLE_FORMAT = "gen9randombattle"
# LOCAL_SERVER_URL = "ws://localhost:8000/showdown/websocket"
# LOCAL_SERVER_CONFIG = ServerConfiguration(LOCAL_SERVER_URL, None)
# MAX_CONCURRENT_BATTLES = 1 
# BATCH_SIZE = 512           

# NUM_EPISODES = 10000 
# SAVE_INTERVAL = 500
# STEP_TIMEOUT = 600

# WIN_PERCENTAGE_THRESHOLD = 0.70 
# EPISODES_PER_TIER_EVAL = 100 

# STAGE_RANDOM = "stage_random_player"
# STAGE_SELF_PLAY_PREFIX = "stage_self_play_iteration_" 
# STAGE_HEURISTIC = "stage_heuristic_player_v2"
# MAX_SELF_PLAY_ITERATIONS = 10 
# MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT = 14 
# POKEMON_SHOWDOWN_USERNAME_MAX_LEN = 18

# LOGS_DIR = Path("logs")
# CHECKPOINT_DIR = Path("checkpoints")
# SNAPSHOT_DIR = CHECKPOINT_DIR / "self_play_snapshots"

# LOGS_DIR.mkdir(exist_ok=True)
# CHECKPOINT_DIR.mkdir(exist_ok=True)
# SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True) 

# logger = logging.getLogger(__name__)
# # Initial logging setup (ensure it runs only if no handlers are present)
# if not logger.hasHandlers() and not logging.getLogger().hasHandlers(): # Check root logger too
#     logging.basicConfig( # Configure root logger
#         level=logging.INFO,
#         format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S",
#         handlers=[logging.StreamHandler()] # Basic console output for root
#     )
    
#     # Add file handler to the root logger
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
#     file_handler = logging.FileHandler(log_file_path, mode='a')
#     file_handler.setLevel(logging.DEBUG) # File handler logs DEBUG and above
#     # More detailed formatter for the file log
#     file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
#     file_handler.setFormatter(file_formatter)
#     logging.getLogger().addHandler(file_handler)
    
#     # Adjust specific noisy library loggers if necessary
#     logging.getLogger('websockets').setLevel(logging.WARNING)
    
#     logger.info("Root logging configured. Console: INFO (default from basicConfig), File: DEBUG.")


# class BattleLogger:
#     def __init__(self, log_dir: Path):
#         self.log_dir = log_dir
#         self.log_dir.mkdir(parents=True, exist_ok=True)

#     def end_battle(self, battle_tag: str, final_reward: float, winner: str, total_turns: int):
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         battle_log = {
#             "battle_tag": battle_tag, "end_time": timestamp,
#             "final_reward": final_reward, "winner": winner, "total_turns": total_turns
#         }
#         log_file = self.log_dir / f"battle_{battle_tag}_{timestamp}.json"
#         try:
#             with open(log_file, 'w') as f: json.dump(battle_log, f, indent=2)
#         except Exception as e:
#             logger.error(f"Failed to save battle log for {battle_tag}: {e}")


# class BattleManager:
#     def __init__(self, rl_player_main_agent: TransformerRLPlayer, initial_stage_id: str = STAGE_RANDOM):
#         self.rl_player_main_agent = rl_player_main_agent 
#         self.opponent_player: Player | None = None
#         self.current_stage_id = initial_stage_id
#         self.self_play_iteration_count = 0 
#         self.battle_logger = BattleLogger(LOGS_DIR / "battle_records")
        
#         self._setup_opponent_for_stage() 
#         logger.info(f"BattleManager initialized. Initial stage: {self.current_stage_id}, Opponent: {type(self.opponent_player).__name__}")

#     def _get_snapshot_path(self, iteration: int) -> Path:
#         return SNAPSHOT_DIR / f"self_play_snapshot_{iteration}.pt"

#     def _save_rl_player_snapshot(self, iteration: int):
#         snapshot_path = self._get_snapshot_path(iteration)
#         logger.info(f"Saving RL player model snapshot for self-play iteration {iteration} to {snapshot_path}")
#         torch.save(self.rl_player_main_agent.action_model.state_dict(), snapshot_path)

#     def _load_opponent_model_from_snapshot(self, iteration: int, opponent_model_architecture: torch.nn.Module):
#         snapshot_path = self._get_snapshot_path(iteration)
#         if snapshot_path.exists():
#             logger.info(f"Loading opponent model from snapshot: {snapshot_path}")
#             opponent_model_architecture.load_state_dict(torch.load(snapshot_path, map_location=self.rl_player_main_agent.device))
#             return True
#         else:
#             logger.error(f"Snapshot file not found for iteration {iteration}: {snapshot_path}")
#             return False

#     def _setup_opponent_for_stage(self): 
#         logger.info(f"BattleManager: Configuring opponent for stage: {self.current_stage_id}")
        
#         base_username_for_opponent = getattr(self.rl_player_main_agent, 'username', "RLAgent")
#         if base_username_for_opponent is None: 
#             base_username_for_opponent = "RLAgent" # Fallback
        
#         # Truncate base_username if it's too long to leave space for suffix
#         if len(base_username_for_opponent) > MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT:
#             base_username_for_opponent = base_username_for_opponent[:MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT]
#             logger.warning(f"RL Player username truncated to '{base_username_for_opponent}' for snapshot opponent naming.")


#         if self.current_stage_id == STAGE_RANDOM:
#             self.opponent_player = RandomPlayer(
#                 battle_format=BATTLE_FORMAT, 
#                 server_configuration=LOCAL_SERVER_CONFIG,
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES, 
#                 log_level=logging.WARNING 
#             )
#         elif self.current_stage_id == STAGE_HEURISTIC:
#             self.opponent_player = HeuristicBotV2(
#                 battle_format=BATTLE_FORMAT, 
#                 server_configuration=LOCAL_SERVER_CONFIG,
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES,
#                 log_level=logging.WARNING 
#             )
#         elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
#             snapshot_iteration_to_load = self.self_play_iteration_count
            
#             opponent_model_arch = PokemonActionTransformer( 
#                 d_model=settings.D_MODEL, nhead=settings.N_HEAD,
#                 num_encoder_layers=settings.NUM_ENCODER_LAYERS,
#                 dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
#                 num_base_actions=settings.NUM_BASE_ACTIONS,
#                 num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT
#             ).to(self.rl_player_main_agent.device)

#             if not self._load_opponent_model_from_snapshot(snapshot_iteration_to_load, opponent_model_arch):
#                 logger.error(f"Critical: Failed to load snapshot for self-play iter {snapshot_iteration_to_load}. Fallback to RandomPlayer.")
#                 self.current_stage_id = STAGE_RANDOM 
#                 self._setup_opponent_for_stage() 
#                 return

#             opponent_username = f"{base_username_for_opponent}_s{snapshot_iteration_to_load}"
#             if len(opponent_username) > POKEMON_SHOWDOWN_USERNAME_MAX_LEN:
#                 opponent_username = opponent_username[:POKEMON_SHOWDOWN_USERNAME_MAX_LEN] # Hard truncate
#                 logger.warning(f"Generated opponent username '{opponent_username}' was further truncated to meet Showdown limits.")
            
#             # Use AccountConfiguration as per poke-env documentation for Player.__init__
#             opponent_account_cfg = AccountConfiguration(
#                 username=opponent_username, 
#                 password=None # No password for local/snapshot opponents
#             )
            
#             self.opponent_player = TransformerRLPlayer(
#                 state_processor=copy.deepcopy(self.rl_player_main_agent.state_processor), 
#                 action_model=opponent_model_arch, 
#                 device=self.rl_player_main_agent.device,
#                 sample_actions=True, 
#                 track_battle_history=False,
#                 battle_format=BATTLE_FORMAT,
#                 server_configuration=LOCAL_SERVER_CONFIG, 
#                 max_concurrent_battles=MAX_CONCURRENT_BATTLES,
#                 account_configuration=opponent_account_cfg, # Pass the AccountConfiguration object
#                 log_level=logging.WARNING 
#             )
#         else:
#             logger.error(f"Unknown stage ID: {self.current_stage_id}. Defaulting to RandomPlayer.")
#             self.current_stage_id = STAGE_RANDOM
#             self._setup_opponent_for_stage() 
#             return
        
#         opponent_type_name = type(self.opponent_player).__name__
#         if self.opponent_player and hasattr(self.opponent_player, 'logger'):
#              self.opponent_player.logger.setLevel(logging.WARNING) 
#         logger.info(f"BattleManager: Opponent for stage '{self.current_stage_id}' set to {opponent_type_name}")

#     async def advance_stage_if_ready(self, current_win_rate: float) -> bool: 
#         stage_advanced = False
#         current_opponent_name_for_log = type(self.opponent_player).__name__ if self.opponent_player else "None"
        
#         if current_win_rate < WIN_PERCENTAGE_THRESHOLD:
#             # logger.info(f"BattleManager: Win rate {current_win_rate:.2%} vs {current_opponent_name_for_log} (Stage: {self.current_stage_id}) is below threshold {WIN_PERCENTAGE_THRESHOLD:.2%}. Not advancing.")
#             return False

#         logger.info(f"BattleManager: Win rate {current_win_rate:.2%} met! Attempting to advance from stage {self.current_stage_id}.")

#         if self.opponent_player and hasattr(self.opponent_player, 'stop_listening'):
#             logger.info(f"BattleManager: Stopping current opponent {current_opponent_name_for_log}...")
#             try:
#                 await self.opponent_player.stop_listening(force=True)
#                 logger.info(f"BattleManager: Stopped opponent {current_opponent_name_for_log}.")
#             except Exception as e:
#                 logger.error(f"BattleManager: Error stopping opponent {current_opponent_name_for_log}: {e}")
#         self.opponent_player = None

#         if self.current_stage_id == STAGE_RANDOM:
#             self._save_rl_player_snapshot(iteration=0) 
#             self.self_play_iteration_count = 0 
#             self.current_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"
#             stage_advanced = True
#         elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
#             next_snapshot_iteration = self.self_play_iteration_count + 1 
#             self._save_rl_player_snapshot(iteration=next_snapshot_iteration)
            
#             self.self_play_iteration_count += 1 
            
#             if self.self_play_iteration_count < MAX_SELF_PLAY_ITERATIONS:
#                 self.current_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"
#             else: 
#                 self.current_stage_id = STAGE_HEURISTIC
#             stage_advanced = True
#         elif self.current_stage_id == STAGE_HEURISTIC:
#             logger.info("BattleManager: Currently at the final stage (Heuristic Player). Will refresh opponent if policy updated.")
#             # No stage advancement, but allow re-setup to refresh HeuristicBot if called after policy update
#             stage_advanced = True 
#         else:
#             logger.error(f"BattleManager: Unknown current stage {self.current_stage_id} during advancement logic.")
#             return False

#         if stage_advanced:
#             self._setup_opponent_for_stage()
#             if self.opponent_player:
#                 await asyncio.sleep(0.5) 
#             else: 
#                 logger.error(f"BattleManager: Failed to setup opponent for new stage {self.current_stage_id}")
#                 return False # Indicate that setup failed
        
#         return stage_advanced


# async def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
#     logger.info(f"Main: Using device: {device}")

#     state_processor = GameStateInputProcessor(d_model=settings.D_MODEL, max_seq_len=settings.MAX_SEQ_LEN).to(device)
#     action_model = PokemonActionTransformer(
#         d_model=settings.D_MODEL, nhead=settings.N_HEAD, num_encoder_layers=settings.NUM_ENCODER_LAYERS,
#         dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
#         num_base_actions=settings.NUM_BASE_ACTIONS, num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,
#         dropout=settings.DROPOUT
#     ).to(device)

#     rl_player_agent = TransformerRLPlayer(
#         state_processor=state_processor, action_model=action_model, device=device,
#         sample_actions=True, battle_format=BATTLE_FORMAT,
#         server_configuration=LOCAL_SERVER_CONFIG, max_concurrent_battles=MAX_CONCURRENT_BATTLES,
#         log_level=logging.INFO 
#     )
#     logger.info(f"Main: RL Player {type(rl_player_agent).__name__} created. Allowing time for connection...")
#     await asyncio.sleep(0.75) 
    
#     username_log = getattr(rl_player_agent, 'username', 'Not set/Default')
#     logger.info(f"Main: RL Player username: {username_log}.")

#     trainer = PokemonRLTrainer(
#         player=rl_player_agent, learning_rate=settings.LEARNING_RATE, gamma=settings.GAMMA,
#         gae_lambda=settings.GAE_LAMBDA, clip_ratio=settings.CLIP_RATIO,
#         value_coef=settings.VALUE_COEF, entropy_coef=settings.ENTROPY_COEF,
#         max_grad_norm=settings.MAX_GRAD_NORM, win_bonus=settings.REWARD_VICTORY_FACTOR,
#         loss_penalty=-settings.REWARD_VICTORY_FACTOR, device=device,
#         n_steps=BATCH_SIZE, batch_size=BATCH_SIZE, n_epochs=settings.PPO_EPOCHS
#     )

#     battle_manager = BattleManager(rl_player_agent)

#     wins_current_stage_eval = 0
#     battles_current_stage_eval = 0

#     logger.info(f"Main: Starting training for {NUM_EPISODES} training steps...")
#     try:
#         for training_step in range(NUM_EPISODES):
#             current_stage_log = battle_manager.current_stage_id
#             opponent_type_log = type(battle_manager.opponent_player).__name__ if battle_manager.opponent_player else "None"
#             logger.info(f"--- Training Step {training_step + 1}/{NUM_EPISODES} (Current Stage: {current_stage_log}, Opponent: {opponent_type_log}) ---")
#             step_start_time = asyncio.get_event_loop().time()

#             if (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0):
#                 if battles_current_stage_eval > 0:
#                     win_rate = wins_current_stage_eval / battles_current_stage_eval
#                     logger.info(f"Main: Stage Evaluation after {EPISODES_PER_TIER_EVAL} steps: "
#                                 f"Win rate vs {opponent_type_log} (Stage: {current_stage_log}) "
#                                 f"is {win_rate:.2%} ({wins_current_stage_eval}/{battles_current_stage_eval} wins).")
                    
#                     advanced = await battle_manager.advance_stage_if_ready(win_rate)
#                     if advanced:
#                         logger.info(f"Main: Stage advanced or opponent refreshed. New stage: {battle_manager.current_stage_id}, New opponent: {type(battle_manager.opponent_player).__name__}")
#                 else:
#                     logger.info("Main: Stage evaluation period ended, but no battles recorded. Staying on current stage.")
                
#                 wins_current_stage_eval = 0
#                 battles_current_stage_eval = 0
            
#             if not battle_manager.opponent_player:
#                 logger.error("Main: CRITICAL - No opponent set. Skipping step.")
#                 await asyncio.sleep(5)
#                 continue
            
#             logger.info(f"Main: Initiating {MAX_CONCURRENT_BATTLES} battles against {type(battle_manager.opponent_player).__name__}...")
#             try:
#                 await rl_player_agent.battle_against(battle_manager.opponent_player, n_battles=MAX_CONCURRENT_BATTLES)
#                 await asyncio.sleep(1.0)
#             except Exception as e:
#                 logger.exception(f"Main: Failed to initiate battles: {e}")
#                 continue

#             active_battles = set(rl_player_agent.battles.keys())
#             if not active_battles: logger.warning("Main: No battles started.")
#             else:
#                 logger.info(f"Main: Started {len(active_battles)} battles. Waiting for completion...")
#                 battles_finished_this_loop = 0
#                 while active_battles:
#                     if asyncio.get_event_loop().time() - step_start_time > STEP_TIMEOUT:
#                         logger.warning(f"Main: Battle phase timeout. {len(active_battles)} battles remaining.")
#                         active_battles.clear()
#                         break
#                     for battle_tag in list(active_battles):
#                         battle = rl_player_agent.battles.get(battle_tag)
#                         if not battle: active_battles.discard(battle_tag); continue
#                         if battle.finished:
#                             active_battles.discard(battle_tag)
#                             battles_finished_this_loop += 1
#                             battles_current_stage_eval += 1
#                             if battle.won: wins_current_stage_eval += 1
#                     if active_battles: await asyncio.sleep(0.5)
#                 logger.info(f"Main: {battles_finished_this_loop} battles finished this step's loop.")

#             logger.info("Main: Processing battle data...")
#             completed_battles_snapshot = rl_player_agent.battles.copy()
#             total_rewards_for_step = []
#             trajectories_processed_in_step = 0
            
#             for battle_tag, battle_obj in completed_battles_snapshot.items():
#                 if not battle_obj.finished: continue
#                 try:
#                     trajectory = trainer.process_battle_experience(battle_obj)
#                     if trajectory:
#                         trainer.rollout_buffer.add_trajectory(trajectory)
#                         total_reward_for_battle = sum(trajectory.rewards)
#                         total_rewards_for_step.append(total_reward_for_battle)
#                         trajectories_processed_in_step += 1
#                         winner = "rl_player" if battle_obj.won else ("opponent" if battle_obj.lost else "draw")
#                         battle_manager.battle_logger.end_battle(
#                             battle_tag=battle_tag, final_reward=total_reward_for_battle,
#                             winner=winner, total_turns=battle_obj.turn
#                         )
#                 except Exception as process_err:
#                     logger.exception(f"Main: Error processing battle data for {battle_tag}: {process_err}")
            
#             if trajectories_processed_in_step > 0:
#                 avg_reward_for_step = sum(total_rewards_for_step) / trajectories_processed_in_step
#                 logger.info(f"Main: Training Step {training_step + 1} Data Summary: Avg reward: {avg_reward_for_step:.2f} from {trajectories_processed_in_step} trajectories.")
#             elif len(completed_battles_snapshot) > 0:
#                  logger.info(f"Main: Training Step {training_step + 1}: {len(completed_battles_snapshot)} battles in snapshot, no trajectories processed.")
#             else:
#                 logger.info(f"Main: Training Step {training_step + 1}: No battles in snapshot to process.")

#             if trainer.should_update():
#                 logger.info(f"Main: Starting policy update (Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps})...")
#                 try:
#                     trainer.update_policy()
#                     logger.info("Main: Policy update completed successfully.")
#                     # If policy updated while against heuristic or final self-play snapshot, "refresh" that opponent
#                     # by re-setting it up. This ensures it's a fresh instance if it has internal state.
#                     # For self-play snapshots, the snapshot itself is fixed, but re-instantiating the player
#                     # object might be useful. For heuristic, it's definitely good.
#                     if battle_manager.current_stage_id == STAGE_HEURISTIC or \
#                        (battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX) and \
#                         battle_manager.self_play_iteration_count == MAX_SELF_PLAY_ITERATIONS -1) : # Last self-play iter
#                         logger.info(f"Main: Policy updated against final stage opponent ({battle_manager.current_stage_id}). Refreshing opponent instance.")
#                         await battle_manager.advance_stage_if_ready(1.0) # Pass 1.0 to force re-setup of current stage if it's final

#                 except Exception as train_err:
#                     logger.exception(f"Main: Error during policy update: {train_err}")
#             else:
#                 logger.info(f"Main: Not enough data for update. Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps}")

#             rl_player_agent.battles.clear() 
#             if hasattr(rl_player_agent, 'battle_data') and isinstance(rl_player_agent.battle_data, dict):
#                  rl_player_agent.battle_data.clear() 

#             if (training_step + 1) % SAVE_INTERVAL == 0:
#                 main_checkpoint_path = CHECKPOINT_DIR / f"rl_agent_step_{training_step + 1}.pt"
#                 trainer.save_checkpoint(str(main_checkpoint_path)) 
#                 logger.info(f"Main: RL Agent Checkpoint saved to {main_checkpoint_path}")

#             await asyncio.sleep(0.1) 

#     except KeyboardInterrupt: logger.info("Main: Training interrupted by user.")
#     except Exception as e: logger.exception(f"Main: An unexpected error: {e}")
#     finally:
#         logger.info("Main: Starting cleanup...")
#         try:
#             if hasattr(rl_player_agent, 'stop_listening'):
#                 if asyncio.iscoroutinefunction(rl_player_agent.stop_listening): await rl_player_agent.stop_listening(force=True)
#                 else: rl_player_agent.stop_listening(force=True)
#                 logger.info(f"Main: RL Player {getattr(rl_player_agent, 'username', '')} stop performed.")
#             if battle_manager.opponent_player and hasattr(battle_manager.opponent_player, 'stop_listening'):
#                 if asyncio.iscoroutinefunction(battle_manager.opponent_player.stop_listening): await battle_manager.opponent_player.stop_listening(force=True)
#                 else: battle_manager.opponent_player.stop_listening(force=True)
#                 logger.info(f"Main: Opponent {type(battle_manager.opponent_player).__name__} stop performed.")
#             logger.info("Main: Cleanup completed.")
#         except Exception as cleanup_err: logger.exception(f"Main: Error during cleanup: {cleanup_err}")

# if __name__ == "__main__":
#     LOGS_DIR.mkdir(exist_ok=True) 
#     try:
#         asyncio.run(main())
#     except KeyboardInterrupt: logger.info("Script stopped by user.")
#     except Exception as e: logger.exception("Unhandled error in __main__ execution")
