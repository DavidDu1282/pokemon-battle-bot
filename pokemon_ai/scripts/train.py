# pokemon_ai/scripts/train.py
import torch
import asyncio
import logging
import json
import numpy as np
import copy
import glob # For finding snapshot files
import re # For parsing snapshot filenames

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
SAVE_INTERVAL = 500 # General checkpoint save interval
STEP_TIMEOUT = 600

WIN_PERCENTAGE_THRESHOLD = 0.70 # For advancing curriculum stages
EPISODES_PER_TIER_EVAL = 100
REBASE_WIN_RATE_THRESHOLD = 0.30
# New: For saving best-vs-opponent snapshots
BEST_VS_OPPONENT_MIN_WIN_RATE = 0.55 # Must be >50% to be considered a "best" for this

STAGE_RANDOM = "stage_random_player"
STAGE_SELF_PLAY_PREFIX = "stage_self_play_iteration_"
STAGE_HEURISTIC = "stage_heuristic_player_v2"
MAX_SELF_PLAY_ITERATIONS = 10
MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT = 12 # Adjusted for potentially longer suffixes
POKEMON_SHOWDOWN_USERNAME_MAX_LEN = 18

LOGS_DIR = Path("logs")
CHECKPOINT_DIR = Path("checkpoints")
# Directory for self-play curriculum progression snapshots
CURRICULUM_SNAPSHOT_DIR = CHECKPOINT_DIR / "self_play_curriculum_snapshots"
# New directory for snapshots that were best against a specific opponent
BEST_VS_OPPONENT_SNAPSHOT_DIR = CHECKPOINT_DIR / "best_vs_opponent_snapshots"
BEST_OPPONENT_SPECIFIC_STATS_FILE = CHECKPOINT_DIR / "best_opponent_specific_stats.json"


LOGS_DIR.mkdir(exist_ok=True)
CHECKPOINT_DIR.mkdir(exist_ok=True)
CURRICULUM_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
BEST_VS_OPPONENT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

logger = logging.getLogger(__name__)
if not logger.hasHandlers() and not logging.getLogger().hasHandlers():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S", handlers=[logging.StreamHandler()]
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
    file_handler.setFormatter(file_formatter); logging.getLogger().addHandler(file_handler)
    logging.getLogger('websockets').setLevel(logging.WARNING)
    logger.info("Root logging configured.")

class BattleLogger: # Unchanged from your provided script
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
                 initial_self_play_iteration: int = 0):
        self.rl_player_main_agent = rl_player_main_agent
        self.opponent_player: Player | None = None
        self.current_stage_id = initial_stage_id # This will be the key identifier for the opponent
        self.self_play_iteration_count = initial_self_play_iteration
        self.battle_logger = BattleLogger(LOGS_DIR / "battle_records")
        self._setup_opponent_for_stage()
        logger.info(f"BattleManager initialized. Initial stage: {self.current_stage_id} (Self-play iter: {self.self_play_iteration_count}), Opponent: {type(self.opponent_player).__name__ if self.opponent_player else 'None'}")

    def _get_curriculum_snapshot_path(self, iteration: int) -> Path:
        return CURRICULUM_SNAPSHOT_DIR / f"self_play_snapshot_{iteration}.pt"

    def _save_rl_player_curriculum_snapshot(self, iteration: int): # For curriculum progression
        snapshot_path = self._get_curriculum_snapshot_path(iteration)
        logger.info(f"Saving RL player CURRICULUM snapshot for iter {iteration} to {snapshot_path}")
        torch.save(self.rl_player_main_agent.action_model.state_dict(), snapshot_path)

    def _load_model_from_path(self, model_path: Path, model_architecture: torch.nn.Module) -> bool:
        if model_path.exists():
            logger.info(f"Loading model from path: {model_path}")
            try:
                model_architecture.load_state_dict(torch.load(model_path, map_location=self.rl_player_main_agent.device))
                model_architecture.to(self.rl_player_main_agent.device) # Ensure model is on the correct device
                return True
            except Exception as e:
                logger.error(f"Error loading model from {model_path}: {e}")
                return False
        else:
            logger.error(f"Model file not found at path: {model_path}")
            return False

    def _setup_opponent_for_stage(self):
        logger.info(f"BattleManager: Configuring opponent for stage: {self.current_stage_id} (Self-play iter count for opponent: {self.self_play_iteration_count})")
        base_username = getattr(self.rl_player_main_agent, 'username', "RLAgent")
        if base_username is None: base_username = "RLAgent"
        if len(base_username) > MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT:
            base_username = base_username[:MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT]

        opponent_log_level = logging.WARNING

        if self.current_stage_id == STAGE_RANDOM:
            self.opponent_player = RandomPlayer(battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG,max_concurrent_battles=MAX_CONCURRENT_BATTLES, log_level=opponent_log_level)
        elif self.current_stage_id == STAGE_HEURISTIC:
            self.opponent_player = HeuristicBotV2(battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG,max_concurrent_battles=MAX_CONCURRENT_BATTLES,log_level=opponent_log_level)
        elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
            snapshot_iter_for_opponent = self.self_play_iteration_count

            opponent_model_arch = PokemonActionTransformer(d_model=settings.D_MODEL, nhead=settings.N_HEAD,num_encoder_layers=settings.NUM_ENCODER_LAYERS,dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,num_base_actions=settings.NUM_BASE_ACTIONS,num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT).to(self.rl_player_main_agent.device)

            snapshot_path_to_load = self._get_curriculum_snapshot_path(snapshot_iter_for_opponent)
            if not self._load_model_from_path(snapshot_path_to_load, opponent_model_arch):
                logger.error(f"CRITICAL: Failed to load curriculum snapshot {snapshot_iter_for_opponent} for self-play opponent. Fallback to RandomPlayer.")
                self.current_stage_id = STAGE_RANDOM; self.self_play_iteration_count = 0; self._setup_opponent_for_stage(); return

            opp_username = f"{base_username}_cs{snapshot_iter_for_opponent}" # cs for curriculum snapshot
            if len(opp_username) > POKEMON_SHOWDOWN_USERNAME_MAX_LEN: opp_username = opp_username[:POKEMON_SHOWDOWN_USERNAME_MAX_LEN]

            opp_acc_cfg = AccountConfiguration(username=opp_username, password=None)
            self.opponent_player = TransformerRLPlayer(state_processor=copy.deepcopy(self.rl_player_main_agent.state_processor), action_model=opponent_model_arch, device=self.rl_player_main_agent.device, sample_actions=True, track_battle_history=False, battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG, max_concurrent_battles=MAX_CONCURRENT_BATTLES, account_configuration=opp_acc_cfg, log_level=opponent_log_level)
        else:
            logger.error(f"Unknown stage ID: {self.current_stage_id}. Defaulting to RandomPlayer."); self.current_stage_id = STAGE_RANDOM; self.self_play_iteration_count = 0; self._setup_opponent_for_stage(); return

        opp_type_name = type(self.opponent_player).__name__
        if self.opponent_player and hasattr(self.opponent_player, 'logger'): self.opponent_player.logger.setLevel(opponent_log_level)
        logger.info(f"BattleManager: Opponent for stage '{self.current_stage_id}' set to {opp_type_name}")

    async def advance_stage_if_ready(self, current_win_rate: float) -> tuple[bool, bool]:
        stage_advanced_flag = False; stats_should_be_reset = False
        current_opp_name_log = type(self.opponent_player).__name__ if self.opponent_player else "None"
        if current_win_rate < WIN_PERCENTAGE_THRESHOLD: return False, False
        logger.info(f"BattleManager: Win rate {current_win_rate:.2%} met! Advancing from stage {self.current_stage_id}.")
        if self.opponent_player and hasattr(self.opponent_player, 'stop_listening'):
            try:
                stop_func = self.opponent_player.stop_listening
                if asyncio.iscoroutinefunction(stop_func):
                    await stop_func(force=True)
                else:
                    stop_func(force=True)
                logger.info(f"BattleManager: Stopped opponent {current_opp_name_log}.")
            except Exception as e: logger.error(f"Error stopping opponent {current_opp_name_log}: {e}")
        self.opponent_player = None; next_stage_id = ""
        if self.current_stage_id == STAGE_RANDOM:
            self._save_rl_player_curriculum_snapshot(iteration=0)
            self.self_play_iteration_count = 0
            next_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"; stage_advanced_flag = True
        elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
            next_curriculum_snapshot_iter = self.self_play_iteration_count + 1
            self._save_rl_player_curriculum_snapshot(iteration=next_curriculum_snapshot_iter)
            self.self_play_iteration_count += 1
            if self.self_play_iteration_count < MAX_SELF_PLAY_ITERATIONS: next_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"
            else: next_stage_id = STAGE_HEURISTIC
            stage_advanced_flag = True
        elif self.current_stage_id == STAGE_HEURISTIC:
            logger.info("BattleManager: Win rate met vs Heuristic. Refreshing Heuristic opponent."); next_stage_id = STAGE_HEURISTIC
            stage_advanced_flag = False; stats_should_be_reset = True
        else: logger.error(f"Unknown current stage {self.current_stage_id} for advancement."); return False, False
        if next_stage_id:
            self.current_stage_id = next_stage_id; self._setup_opponent_for_stage()
            if self.opponent_player:
                await asyncio.sleep(0.5)
                if stage_advanced_flag: logger.info(f"Switched to stage {self.current_stage_id}. New opponent: {type(self.opponent_player).__name__}.")
                stats_should_be_reset = True
            else: logger.error(f"Failed to setup opponent for stage {self.current_stage_id}"); return False, False
        return stage_advanced_flag, stats_should_be_reset

def find_latest_snapshot_iteration(snapshot_dir: Path, prefix: str) -> int:
    latest_iter = -1
    try:
        snapshot_files = glob.glob(str(snapshot_dir / f"{prefix}*.pt"))
        if not snapshot_files: return -1
        for f_path_str in snapshot_files:
            f_path = Path(f_path_str)
            match = re.search(r'_(\d+)\.pt$', f_path.name)
            if match:
                iter_num = int(match.group(1))
                if iter_num > latest_iter: latest_iter = iter_num
            else: logger.warning(f"Could not parse iteration number from snapshot file: {f_path.name} in {snapshot_dir}")
        if latest_iter > -1: logger.info(f"Found latest '{prefix}*' snapshot in {snapshot_dir}: iteration {latest_iter}")
        else: logger.info(f"No valid '{prefix}*' snapshots found in {snapshot_dir}.")
    except Exception as e: logger.error(f"Error scanning for {prefix} snapshots in {snapshot_dir}: {e}"); return -1
    return latest_iter

def load_opponent_specific_best_stats() -> dict:
    if BEST_OPPONENT_SPECIFIC_STATS_FILE.exists():
        try:
            with open(BEST_OPPONENT_SPECIFIC_STATS_FILE, 'r') as f:
                return json.load(f)
        except Exception as e:
            logger.error(f"Failed to load opponent specific best stats from {BEST_OPPONENT_SPECIFIC_STATS_FILE}: {e}")
    return {}

def save_opponent_specific_best_stats(stats: dict):
    try:
        with open(BEST_OPPONENT_SPECIFIC_STATS_FILE, 'w') as f:
            json.dump(stats, f, indent=2)
    except Exception as e:
        logger.error(f"Failed to save opponent specific best stats to {BEST_OPPONENT_SPECIFIC_STATS_FILE}: {e}")

def get_best_vs_opponent_snapshot_filename(stage_id: str) -> str:
    safe_stage_id = re.sub(r'[^\w\.-]', '_', stage_id)
    return f"best_agent_vs_{safe_stage_id}.pt"

async def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); logger.info(f"Main: Using device: {device}")
    state_processor = GameStateInputProcessor(d_model=settings.D_MODEL, max_seq_len=settings.MAX_SEQ_LEN).to(device)
    rl_agent_action_model = PokemonActionTransformer(d_model=settings.D_MODEL, nhead=settings.N_HEAD, num_encoder_layers=settings.NUM_ENCODER_LAYERS,dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,num_base_actions=settings.NUM_BASE_ACTIONS, num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,dropout=settings.DROPOUT).to(device)
    rl_player_agent = TransformerRLPlayer(state_processor=state_processor, action_model=rl_agent_action_model, device=device,sample_actions=True, battle_format=BATTLE_FORMAT,server_configuration=LOCAL_SERVER_CONFIG, max_concurrent_battles=MAX_CONCURRENT_BATTLES,log_level=logging.INFO)

    initial_stage_id_for_bm = STAGE_RANDOM
    initial_self_play_iter_for_bm = 0
    opponent_specific_best_stats = load_opponent_specific_best_stats()

    latest_curriculum_snapshot_iter = find_latest_snapshot_iteration(CURRICULUM_SNAPSHOT_DIR, "self_play_snapshot_")
    natural_resume_stage_id = STAGE_RANDOM
    natural_resume_self_play_iter = 0

    if latest_curriculum_snapshot_iter >= 0:
        natural_resume_self_play_iter = latest_curriculum_snapshot_iter
        natural_resume_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{natural_resume_self_play_iter}"
        logger.info(f"Natural resume point: RL Agent will face opponent of stage '{natural_resume_stage_id}' (curriculum snapshot {latest_curriculum_snapshot_iter}).")
    else:
        logger.info("No curriculum snapshots found. Natural starting opponent is RandomPlayer.")

    loaded_from_best_vs_opponent_snapshot = False
    if natural_resume_stage_id != STAGE_RANDOM and natural_resume_stage_id in opponent_specific_best_stats:
        best_info = opponent_specific_best_stats[natural_resume_stage_id]
        best_vs_snapshot_filename = best_info.get('snapshot_filename')
        if best_vs_snapshot_filename:
            best_vs_snapshot_path = BEST_VS_OPPONENT_SNAPSHOT_DIR / best_vs_snapshot_filename
            if best_vs_snapshot_path.exists():
                logger.info(f"Found 'best-vs-opponent' snapshot for RL Agent to use against stage '{natural_resume_stage_id}': {best_vs_snapshot_path}")
                try:
                    rl_player_agent.action_model.load_state_dict(torch.load(best_vs_snapshot_path, map_location=device))
                    rl_player_agent.action_model.to(device)
                    initial_stage_id_for_bm = natural_resume_stage_id
                    initial_self_play_iter_for_bm = natural_resume_self_play_iter
                    loaded_from_best_vs_opponent_snapshot = True
                    logger.info(f"RL agent model loaded from 'best-vs-{natural_resume_stage_id}' snapshot. Will start against this stage.")
                except Exception as e:
                    logger.error(f"Failed to load 'best-vs-opponent' snapshot {best_vs_snapshot_path}: {e}. Will attempt curriculum fallback.")
            else:
                logger.warning(f"'best-vs-opponent' snapshot file '{best_vs_snapshot_filename}' listed in stats not found at: {best_vs_snapshot_path}")

    if not loaded_from_best_vs_opponent_snapshot and latest_curriculum_snapshot_iter >= 0:
        curriculum_snapshot_to_load_agent_from = CURRICULUM_SNAPSHOT_DIR / f"self_play_snapshot_{latest_curriculum_snapshot_iter}.pt"
        if curriculum_snapshot_to_load_agent_from.exists():
            logger.info(f"Loading RL agent model from latest curriculum snapshot: {curriculum_snapshot_to_load_agent_from}")
            try:
                rl_player_agent.action_model.load_state_dict(torch.load(curriculum_snapshot_to_load_agent_from, map_location=device))
                rl_player_agent.action_model.to(device)
                initial_stage_id_for_bm = natural_resume_stage_id
                initial_self_play_iter_for_bm = natural_resume_self_play_iter
                logger.info(f"RL agent model loaded from curriculum snapshot iter {latest_curriculum_snapshot_iter}. Initial opponent stage: '{initial_stage_id_for_bm}'.")
            except Exception as e:
                logger.error(f"Failed to load RL agent from curriculum snapshot {curriculum_snapshot_to_load_agent_from}: {e}. Agent starts fresh, opponent stage '{initial_stage_id_for_bm}'.")
        else:
             logger.error(f"Curriculum snapshot file for agent ({curriculum_snapshot_to_load_agent_from}) unexpectedly missing. Agent starts fresh, opponent stage '{initial_stage_id_for_bm}'.")

    if initial_stage_id_for_bm == STAGE_RANDOM and not loaded_from_best_vs_opponent_snapshot and latest_curriculum_snapshot_iter < 0 :
         logger.info("No snapshots found for agent or specified opponent. RL agent starts fresh model against RandomPlayer.")
         initial_self_play_iter_for_bm = 0

    logger.info(f"RL Player configured. Allowing time for connection...")
    await asyncio.sleep(0.75); username_log = getattr(rl_player_agent, 'username', 'Not set/Default'); logger.info(f"RL Player username: {username_log}.")

    trainer = PokemonRLTrainer(player=rl_player_agent, learning_rate=settings.LEARNING_RATE, gamma=settings.GAMMA,gae_lambda=settings.GAE_LAMBDA, clip_ratio=settings.CLIP_RATIO,value_coef=settings.VALUE_COEF, entropy_coef=settings.ENTROPY_COEF,max_grad_norm=settings.MAX_GRAD_NORM, win_bonus=settings.REWARD_VICTORY_FACTOR,loss_penalty=-settings.REWARD_VICTORY_FACTOR, device=device,n_steps=BATCH_SIZE, batch_size=BATCH_SIZE, n_epochs=settings.PPO_EPOCHS)
    battle_manager = BattleManager(rl_player_agent, initial_stage_id=initial_stage_id_for_bm, initial_self_play_iteration=initial_self_play_iter_for_bm)

    wins_current_stage_eval = 0; battles_current_stage_eval = 0

    logger.info(f"Main: Starting training for {NUM_EPISODES} training steps...")
    try:
        for training_step in range(NUM_EPISODES):
            current_stage_log = battle_manager.current_stage_id
            opponent_type_log = type(battle_manager.opponent_player).__name__ if battle_manager.opponent_player else "None"
            logger.info(f"--- Training Step {training_step + 1}/{NUM_EPISODES} (Current Stage: {current_stage_log}, Opponent: {opponent_type_log}) ---")
            step_start_time = asyncio.get_event_loop().time()

            if (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0):
                stats_were_reset_this_eval_cycle = False
                if battles_current_stage_eval > 0:
                    win_rate = wins_current_stage_eval / battles_current_stage_eval
                    logger.info(f"Main: Eval (End of Step {training_step}): Win Rate vs {opponent_type_log} (Stage: {current_stage_log}) is {win_rate:.2%} ({wins_current_stage_eval}/{battles_current_stage_eval} wins).")

                    if win_rate > BEST_VS_OPPONENT_MIN_WIN_RATE:
                        current_best_for_stage = opponent_specific_best_stats.get(current_stage_log, {}).get('best_win_rate', 0.0)
                        if win_rate > current_best_for_stage:
                            logger.info(f"New best win rate ({win_rate:.2%}) against stage '{current_stage_log}' (previously {current_best_for_stage:.2%}). Saving agent snapshot.")
                            best_vs_opp_filename = get_best_vs_opponent_snapshot_filename(current_stage_log)
                            best_vs_opp_path = BEST_VS_OPPONENT_SNAPSHOT_DIR / best_vs_opp_filename
                            torch.save(rl_player_agent.action_model.state_dict(), best_vs_opp_path)
                            opponent_specific_best_stats[current_stage_log] = {
                                'best_win_rate': win_rate,
                                'snapshot_filename': best_vs_opp_filename,
                                'timestamp': datetime.now().isoformat()
                            }
                            save_opponent_specific_best_stats(opponent_specific_best_stats)
                            logger.info(f"Saved new best-vs-opponent snapshot to {best_vs_opp_path}")

                    action_taken_this_eval_period = False
                    if battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
                        if win_rate <= REBASE_WIN_RATE_THRESHOLD:
                            logger.warning(f"Win rate {win_rate:.2%} against {current_stage_log} is <= {REBASE_WIN_RATE_THRESHOLD:.0%}. Attempting rebase.")
                            rebased_successfully = False
                            # Attempt 1: Rebase from "best_agent_vs_current_opponent"
                            if current_stage_log in opponent_specific_best_stats:
                                best_info = opponent_specific_best_stats[current_stage_log]
                                best_vs_snapshot_filename = best_info.get('snapshot_filename')
                                if best_vs_snapshot_filename:
                                    best_vs_snapshot_path = BEST_VS_OPPONENT_SNAPSHOT_DIR / best_vs_snapshot_filename
                                    if best_vs_snapshot_path.exists():
                                        logger.info(f"Rebasing: Attempting to load RL agent from its 'best-vs-{current_stage_log}' snapshot: {best_vs_snapshot_path}")
                                        if battle_manager._load_model_from_path(best_vs_snapshot_path, rl_player_agent.action_model):
                                            logger.info(f"RL Agent rebased from 'best-vs-{current_stage_log}' snapshot.")
                                            rebased_successfully = True
                                        else:
                                            logger.error(f"Failed to load 'best-vs-{current_stage_log}' snapshot during rebase attempt.")
                                    else:
                                        logger.warning(f"Rebasing: 'best-vs-{current_stage_log}' snapshot file listed in stats not found.")
                            
                            # Attempt 2: Fallback to rebasing from opponent's curriculum snapshot
                            if not rebased_successfully:
                                logger.info(f"Rebasing: 'best-vs-{current_stage_log}' not available or failed. Attempting rebase from opponent's curriculum snapshot.")
                                snapshot_path_for_curriculum_rebase = battle_manager._get_curriculum_snapshot_path(battle_manager.self_play_iteration_count)
                                if battle_manager._load_model_from_path(snapshot_path_for_curriculum_rebase, rl_player_agent.action_model):
                                    logger.info("RL Agent rebased from opponent's curriculum snapshot.")
                                    rebased_successfully = True
                                else:
                                    logger.error(f"Rebase failed. Curriculum snapshot {snapshot_path_for_curriculum_rebase} not found or failed to load!")
                            
                            if rebased_successfully:
                                trainer.optimizer = torch.optim.Adam(rl_player_agent.action_model.parameters(), lr=settings.LEARNING_RATE)
                                logger.info("Optimizer has been reset after rebasing.")
                                stats_were_reset_this_eval_cycle = True
                                action_taken_this_eval_period = True

                        elif win_rate >= WIN_PERCENTAGE_THRESHOLD:
                            _, stats_reset_by_advance = await battle_manager.advance_stage_if_ready(win_rate)
                            if stats_reset_by_advance: stats_were_reset_this_eval_cycle = True
                            action_taken_this_eval_period = True
                    elif (battle_manager.current_stage_id == STAGE_RANDOM or battle_manager.current_stage_id == STAGE_HEURISTIC) and win_rate >= WIN_PERCENTAGE_THRESHOLD:
                        _, stats_reset_by_advance = await battle_manager.advance_stage_if_ready(win_rate)
                        if stats_reset_by_advance: stats_were_reset_this_eval_cycle = True
                        action_taken_this_eval_period = True

                    if not action_taken_this_eval_period:
                         logger.info(f"Win rate {win_rate:.2%} is between rebase/advance thresholds or no action defined for current stage. Continuing.")
                else:
                    logger.info("Main: Stage evaluation: No battles in this period.")

                if stats_were_reset_this_eval_cycle or battles_current_stage_eval == 0 :
                    logger.info("Main: Evaluation stats for current stage opponent are being reset due to action or no battles.")
                elif (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0) and not stats_were_reset_this_eval_cycle :
                    logger.info("Main: End of eval period, no advancement or rebase. Resetting stats for next period against current opponent.")
                wins_current_stage_eval = 0
                battles_current_stage_eval = 0


            if not battle_manager.opponent_player:
                logger.error("Main: CRITICAL - No opponent set. Skipping step."); await asyncio.sleep(5); continue

            logger.info(f"Main: Initiating {MAX_CONCURRENT_BATTLES} battles against {type(battle_manager.opponent_player).__name__}...")
            try:
                await rl_player_agent.battle_against(battle_manager.opponent_player, n_battles=MAX_CONCURRENT_BATTLES)
                await asyncio.sleep(1.0)
            except Exception as e:
                logger.exception(f"Main: Failed to initiate battles: {e}"); continue

            active_battles = set(rl_player_agent.battles.keys())
            if not active_battles: logger.warning("Main: No battles started after battle_against call.")
            else:
                logger.info(f"Main: Started {len(active_battles)} battles. Waiting for completion...")
                battles_finished_this_loop = 0
                loop_start_time = asyncio.get_event_loop().time()
                while active_battles:
                    if asyncio.get_event_loop().time() - loop_start_time > STEP_TIMEOUT:
                        logger.warning(f"Main: Battle phase timeout ({STEP_TIMEOUT}s). {len(active_battles)} battles remaining in this step."); active_battles.clear(); break
                    for battle_tag in list(active_battles):
                        battle = rl_player_agent.battles.get(battle_tag)
                        if not battle: active_battles.discard(battle_tag); continue
                        if battle.finished:
                            active_battles.discard(battle_tag); battles_finished_this_loop += 1
                            battles_current_stage_eval += 1
                            if battle.won: wins_current_stage_eval += 1
                    if active_battles: await asyncio.sleep(0.5)
                logger.info(f"Main: {battles_finished_this_loop} battles finished this step's loop.")

            logger.info("Main: Processing battle data...")
            completed_battles_snapshot = {k:v for k,v in rl_player_agent.battles.items() if v.finished}
            total_rewards_for_step, trajectories_processed_in_step = [], 0
            for battle_tag, battle_obj in completed_battles_snapshot.items():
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
                avg_reward = sum(total_rewards_for_step)/trajectories_processed_in_step
                logger.info(f"Main: Step {training_step+1} Data Summary: Avg reward {avg_reward:.2f} from {trajectories_processed_in_step} trajectories.")
            else: logger.info(f"Main: Step {training_step+1}: No new trajectories processed from completed battles this step.")

            if trainer.should_update():
                logger.info(f"Main: Updating policy (Buffer size: {len(trainer.rollout_buffer)})...")
                try:
                    trainer.update_policy()
                    logger.info("Main: Policy update completed.")
                    if battle_manager.current_stage_id == STAGE_HEURISTIC or \
                       (battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX) and \
                        battle_manager.self_play_iteration_count == MAX_SELF_PLAY_ITERATIONS -1 and
                        not battle_manager.current_stage_id == STAGE_HEURISTIC):
                        logger.info(f"Main: Policy updated while facing '{battle_manager.current_stage_id}'. Refreshing opponent instance.")
                        await battle_manager.advance_stage_if_ready(1.0)
                except Exception as err: logger.exception(f"Main: Error during policy update: {err}")
            else: logger.info(f"Main: Not enough data for policy update (Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps})")

            rl_player_agent.battles.clear()
            if hasattr(rl_player_agent, 'battle_data'): rl_player_agent.battle_data.clear()

            if (training_step + 1) % SAVE_INTERVAL == 0:
                main_chk_path = CHECKPOINT_DIR / f"rl_agent_step_{training_step + 1}.pt"
                trainer.save_checkpoint(str(main_chk_path)); logger.info(f"Main: RL Agent Checkpoint saved: {main_chk_path}")
            await asyncio.sleep(0.1)

    except KeyboardInterrupt: logger.info("Main: Training interrupted by user.")
    except Exception as e: logger.exception(f"Main: An unexpected error occurred during training: {e}")
    finally:
        logger.info("Main: Starting cleanup...")
        try:
            async def safe_stop_player(player, player_name_desc):
                if player and hasattr(player, 'stop_listening'):
                    stop_func = player.stop_listening
                    logger.info(f"Main: Attempting to stop {player_name_desc}...")
                    if asyncio.iscoroutinefunction(stop_func): await stop_func(force=True)
                    else: stop_func(force=True)
                    logger.info(f"Main: {player_name_desc} stop action performed.")

            await safe_stop_player(rl_player_agent, f"RL Player {getattr(rl_player_agent, 'username', '')}")
            if battle_manager and battle_manager.opponent_player:
                await safe_stop_player(battle_manager.opponent_player, f"Opponent {type(battle_manager.opponent_player).__name__}")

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
# import glob # For finding snapshot files
# import re # For parsing snapshot filenames

# from datetime import datetime
# from pathlib import Path
# from poke_env.player.random_player import RandomPlayer
# from poke_env.player.player import Player
# from poke_env.ps_client.account_configuration import AccountConfiguration # Updated import
# from poke_env.ps_client.server_configuration import ServerConfiguration
# from poke_env.environment.abstract_battle import AbstractBattle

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
# MAX_CONCURRENT_BATTLES = 1
# BATCH_SIZE = 512

# NUM_EPISODES = 10000
# SAVE_INTERVAL = 500 # General checkpoint save interval
# STEP_TIMEOUT = 600

# WIN_PERCENTAGE_THRESHOLD = 0.70 # For advancing curriculum stages
# EPISODES_PER_TIER_EVAL = 100
# REBASE_WIN_RATE_THRESHOLD = 0.30
# # New: For saving best-vs-opponent snapshots
# BEST_VS_OPPONENT_MIN_WIN_RATE = 0.50 # Must be >50% to be considered a "best" for this

# STAGE_RANDOM = "stage_random_player"
# STAGE_SELF_PLAY_PREFIX = "stage_self_play_iteration_"
# STAGE_HEURISTIC = "stage_heuristic_player_v2"
# MAX_SELF_PLAY_ITERATIONS = 10
# MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT = 12 # Adjusted for potentially longer suffixes
# POKEMON_SHOWDOWN_USERNAME_MAX_LEN = 18

# LOGS_DIR = Path("logs")
# CHECKPOINT_DIR = Path("checkpoints")
# # Directory for self-play curriculum progression snapshots
# CURRICULUM_SNAPSHOT_DIR = CHECKPOINT_DIR / "self_play_curriculum_snapshots"
# # New directory for snapshots that were best against a specific opponent
# BEST_VS_OPPONENT_SNAPSHOT_DIR = CHECKPOINT_DIR / "best_vs_opponent_snapshots"
# BEST_OPPONENT_SPECIFIC_STATS_FILE = CHECKPOINT_DIR / "best_opponent_specific_stats.json"


# LOGS_DIR.mkdir(exist_ok=True)
# CHECKPOINT_DIR.mkdir(exist_ok=True)
# CURRICULUM_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)
# BEST_VS_OPPONENT_SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

# logger = logging.getLogger(__name__)
# if not logger.hasHandlers() and not logging.getLogger().hasHandlers():
#     logging.basicConfig(
#         level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
#         datefmt="%Y-%m-%d %H:%M:%S", handlers=[logging.StreamHandler()]
#     )
#     timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#     log_file_path = LOGS_DIR / f"main_training_{timestamp}.log"
#     file_handler = logging.FileHandler(log_file_path, mode='a')
#     file_handler.setLevel(logging.DEBUG)
#     file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
#     file_handler.setFormatter(file_formatter); logging.getLogger().addHandler(file_handler)
#     logging.getLogger('websockets').setLevel(logging.WARNING)
#     logger.info("Root logging configured.")

# class BattleLogger: # Unchanged from your provided script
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
#     def __init__(self, rl_player_main_agent: TransformerRLPlayer,
#                  initial_stage_id: str = STAGE_RANDOM,
#                  initial_self_play_iteration: int = 0):
#         self.rl_player_main_agent = rl_player_main_agent
#         self.opponent_player: Player | None = None
#         self.current_stage_id = initial_stage_id # This will be the key identifier for the opponent
#         self.self_play_iteration_count = initial_self_play_iteration
#         self.battle_logger = BattleLogger(LOGS_DIR / "battle_records")
#         self._setup_opponent_for_stage()
#         logger.info(f"BattleManager initialized. Initial stage: {self.current_stage_id} (Self-play iter: {self.self_play_iteration_count}), Opponent: {type(self.opponent_player).__name__ if self.opponent_player else 'None'}")

#     def _get_curriculum_snapshot_path(self, iteration: int) -> Path:
#         return CURRICULUM_SNAPSHOT_DIR / f"self_play_snapshot_{iteration}.pt"

#     def _save_rl_player_curriculum_snapshot(self, iteration: int): # For curriculum progression
#         snapshot_path = self._get_curriculum_snapshot_path(iteration)
#         logger.info(f"Saving RL player CURRICULUM snapshot for iter {iteration} to {snapshot_path}")
#         torch.save(self.rl_player_main_agent.action_model.state_dict(), snapshot_path)

#     def _load_model_from_path(self, model_path: Path, model_architecture: torch.nn.Module) -> bool:
#         if model_path.exists():
#             logger.info(f"Loading model from path: {model_path}")
#             try:
#                 model_architecture.load_state_dict(torch.load(model_path, map_location=self.rl_player_main_agent.device))
#                 model_architecture.to(self.rl_player_main_agent.device) # Ensure model is on the correct device
#                 return True
#             except Exception as e:
#                 logger.error(f"Error loading model from {model_path}: {e}")
#                 return False
#         else:
#             logger.error(f"Model file not found at path: {model_path}")
#             return False

#     def _setup_opponent_for_stage(self):
#         logger.info(f"BattleManager: Configuring opponent for stage: {self.current_stage_id} (Self-play iter count for opponent: {self.self_play_iteration_count})")
#         base_username = getattr(self.rl_player_main_agent, 'username', "RLAgent")
#         if base_username is None: base_username = "RLAgent"
#         if len(base_username) > MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT:
#             base_username = base_username[:MAX_USERNAME_BASE_LEN_FOR_SNAPSHOT]

#         opponent_log_level = logging.WARNING

#         if self.current_stage_id == STAGE_RANDOM:
#             self.opponent_player = RandomPlayer(battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG,max_concurrent_battles=MAX_CONCURRENT_BATTLES, log_level=opponent_log_level)
#         elif self.current_stage_id == STAGE_HEURISTIC:
#             self.opponent_player = HeuristicBotV2(battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG,max_concurrent_battles=MAX_CONCURRENT_BATTLES,log_level=opponent_log_level)
#         elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
#             snapshot_iter_for_opponent = self.self_play_iteration_count

#             opponent_model_arch = PokemonActionTransformer(d_model=settings.D_MODEL, nhead=settings.N_HEAD,num_encoder_layers=settings.NUM_ENCODER_LAYERS,dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,num_base_actions=settings.NUM_BASE_ACTIONS,num_gimmick_choices=settings.NUM_GIMMICK_CHOICES, dropout=settings.DROPOUT).to(self.rl_player_main_agent.device)

#             snapshot_path_to_load = self._get_curriculum_snapshot_path(snapshot_iter_for_opponent)
#             if not self._load_model_from_path(snapshot_path_to_load, opponent_model_arch):
#                 logger.error(f"CRITICAL: Failed to load curriculum snapshot {snapshot_iter_for_opponent} for self-play opponent. Fallback to RandomPlayer.")
#                 self.current_stage_id = STAGE_RANDOM; self.self_play_iteration_count = 0; self._setup_opponent_for_stage(); return

#             opp_username = f"{base_username}_cs{snapshot_iter_for_opponent}" # cs for curriculum snapshot
#             if len(opp_username) > POKEMON_SHOWDOWN_USERNAME_MAX_LEN: opp_username = opp_username[:POKEMON_SHOWDOWN_USERNAME_MAX_LEN]

#             opp_acc_cfg = AccountConfiguration(username=opp_username, password=None)
#             self.opponent_player = TransformerRLPlayer(state_processor=copy.deepcopy(self.rl_player_main_agent.state_processor), action_model=opponent_model_arch, device=self.rl_player_main_agent.device, sample_actions=True, track_battle_history=False, battle_format=BATTLE_FORMAT, server_configuration=LOCAL_SERVER_CONFIG, max_concurrent_battles=MAX_CONCURRENT_BATTLES, account_configuration=opp_acc_cfg, log_level=opponent_log_level)
#         else:
#             logger.error(f"Unknown stage ID: {self.current_stage_id}. Defaulting to RandomPlayer."); self.current_stage_id = STAGE_RANDOM; self.self_play_iteration_count = 0; self._setup_opponent_for_stage(); return

#         opp_type_name = type(self.opponent_player).__name__
#         if self.opponent_player and hasattr(self.opponent_player, 'logger'): self.opponent_player.logger.setLevel(opponent_log_level)
#         logger.info(f"BattleManager: Opponent for stage '{self.current_stage_id}' set to {opp_type_name}")

#     async def advance_stage_if_ready(self, current_win_rate: float) -> tuple[bool, bool]:
#         stage_advanced_flag = False; stats_should_be_reset = False
#         current_opp_name_log = type(self.opponent_player).__name__ if self.opponent_player else "None"
#         if current_win_rate < WIN_PERCENTAGE_THRESHOLD: return False, False
#         logger.info(f"BattleManager: Win rate {current_win_rate:.2%} met! Advancing from stage {self.current_stage_id}.")
#         if self.opponent_player and hasattr(self.opponent_player, 'stop_listening'):
#             try:
#                 # Ensure stop_listening is awaited if it's a coroutine
#                 stop_func = self.opponent_player.stop_listening
#                 if asyncio.iscoroutinefunction(stop_func):
#                     await stop_func(force=True)
#                 else:
#                     stop_func(force=True)
#                 logger.info(f"BattleManager: Stopped opponent {current_opp_name_log}.")
#             except Exception as e: logger.error(f"Error stopping opponent {current_opp_name_log}: {e}")
#         self.opponent_player = None; next_stage_id = ""
#         if self.current_stage_id == STAGE_RANDOM:
#             self._save_rl_player_curriculum_snapshot(iteration=0)
#             self.self_play_iteration_count = 0
#             next_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"; stage_advanced_flag = True
#         elif self.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
#             next_curriculum_snapshot_iter = self.self_play_iteration_count + 1
#             self._save_rl_player_curriculum_snapshot(iteration=next_curriculum_snapshot_iter)
#             self.self_play_iteration_count += 1
#             if self.self_play_iteration_count < MAX_SELF_PLAY_ITERATIONS: next_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{self.self_play_iteration_count}"
#             else: next_stage_id = STAGE_HEURISTIC
#             stage_advanced_flag = True
#         elif self.current_stage_id == STAGE_HEURISTIC:
#             logger.info("BattleManager: Win rate met vs Heuristic. Refreshing Heuristic opponent."); next_stage_id = STAGE_HEURISTIC
#             stage_advanced_flag = False; stats_should_be_reset = True
#         else: logger.error(f"Unknown current stage {self.current_stage_id} for advancement."); return False, False
#         if next_stage_id:
#             self.current_stage_id = next_stage_id; self._setup_opponent_for_stage()
#             if self.opponent_player:
#                 await asyncio.sleep(0.5)
#                 if stage_advanced_flag: logger.info(f"Switched to stage {self.current_stage_id}. New opponent: {type(self.opponent_player).__name__}.")
#                 stats_should_be_reset = True
#             else: logger.error(f"Failed to setup opponent for stage {self.current_stage_id}"); return False, False
#         return stage_advanced_flag, stats_should_be_reset

# def find_latest_snapshot_iteration(snapshot_dir: Path, prefix: str) -> int:
#     """Scans a directory for the highest numbered snapshot with a given prefix."""
#     latest_iter = -1
#     try:
#         snapshot_files = glob.glob(str(snapshot_dir / f"{prefix}*.pt"))
#         if not snapshot_files: return -1
#         for f_path_str in snapshot_files:
#             f_path = Path(f_path_str)
#             match = re.search(r'_(\d+)\.pt$', f_path.name) # General regex to find _<digits>.pt at end
#             if match:
#                 iter_num = int(match.group(1))
#                 if iter_num > latest_iter: latest_iter = iter_num
#             else: logger.warning(f"Could not parse iteration number from snapshot file: {f_path.name} in {snapshot_dir}")
#         if latest_iter > -1: logger.info(f"Found latest '{prefix}*' snapshot in {snapshot_dir}: iteration {latest_iter}")
#         else: logger.info(f"No valid '{prefix}*' snapshots found in {snapshot_dir}.")
#     except Exception as e: logger.error(f"Error scanning for {prefix} snapshots in {snapshot_dir}: {e}"); return -1
#     return latest_iter

# # --- New Helper Functions for Best-vs-Opponent Snapshots ---
# def load_opponent_specific_best_stats() -> dict:
#     if BEST_OPPONENT_SPECIFIC_STATS_FILE.exists():
#         try:
#             with open(BEST_OPPONENT_SPECIFIC_STATS_FILE, 'r') as f:
#                 return json.load(f)
#         except Exception as e:
#             logger.error(f"Failed to load opponent specific best stats from {BEST_OPPONENT_SPECIFIC_STATS_FILE}: {e}")
#     return {}

# def save_opponent_specific_best_stats(stats: dict):
#     try:
#         with open(BEST_OPPONENT_SPECIFIC_STATS_FILE, 'w') as f:
#             json.dump(stats, f, indent=2)
#     except Exception as e:
#         logger.error(f"Failed to save opponent specific best stats to {BEST_OPPONENT_SPECIFIC_STATS_FILE}: {e}")

# def get_best_vs_opponent_snapshot_filename(stage_id: str) -> str:
#     # Sanitize stage_id for filename
#     safe_stage_id = re.sub(r'[^\w\.-]', '_', stage_id) # Replace non-alphanumeric (except . -) with _
#     return f"best_agent_vs_{safe_stage_id}.pt"
# # --- End New Helper Functions ---

# async def main():
#     device = torch.device("cuda" if torch.cuda.is_available() else "cpu"); logger.info(f"Main: Using device: {device}")
#     state_processor = GameStateInputProcessor(d_model=settings.D_MODEL, max_seq_len=settings.MAX_SEQ_LEN).to(device)
#     rl_agent_action_model = PokemonActionTransformer(d_model=settings.D_MODEL, nhead=settings.N_HEAD, num_encoder_layers=settings.NUM_ENCODER_LAYERS,dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,num_base_actions=settings.NUM_BASE_ACTIONS, num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,dropout=settings.DROPOUT).to(device)
#     rl_player_agent = TransformerRLPlayer(state_processor=state_processor, action_model=rl_agent_action_model, device=device,sample_actions=True, battle_format=BATTLE_FORMAT,server_configuration=LOCAL_SERVER_CONFIG, max_concurrent_battles=MAX_CONCURRENT_BATTLES,log_level=logging.INFO)

#     # --- Resume Logic ---
#     initial_stage_id_for_bm = STAGE_RANDOM
#     initial_self_play_iter_for_bm = 0
#     opponent_specific_best_stats = load_opponent_specific_best_stats() # Load stats

#     # 1. Determine natural resume stage (opponent) from CURRICULUM snapshots
#     latest_curriculum_snapshot_iter = find_latest_snapshot_iteration(CURRICULUM_SNAPSHOT_DIR, "self_play_snapshot_")

#     natural_resume_stage_id = STAGE_RANDOM # This is the stage_id of the OPPONENT
#     natural_resume_self_play_iter = 0    # This is the iteration number for the OPPONENT

#     if latest_curriculum_snapshot_iter >= 0:
#         natural_resume_self_play_iter = latest_curriculum_snapshot_iter
#         natural_resume_stage_id = f"{STAGE_SELF_PLAY_PREFIX}{natural_resume_self_play_iter}"
#         logger.info(f"Natural resume point: RL Agent will face opponent of stage '{natural_resume_stage_id}' (curriculum snapshot {latest_curriculum_snapshot_iter}).")
#     else:
#         logger.info("No curriculum snapshots found. Natural starting opponent is RandomPlayer.")

#     # 2. Try to load RL AGENT from its "best_vs" snapshot for the natural_resume_stage_id (opponent)
#     loaded_from_best_vs_opponent_snapshot = False
#     if natural_resume_stage_id != STAGE_RANDOM and natural_resume_stage_id in opponent_specific_best_stats:
#         best_info = opponent_specific_best_stats[natural_resume_stage_id]
#         best_vs_snapshot_filename = best_info.get('snapshot_filename')
#         if best_vs_snapshot_filename:
#             best_vs_snapshot_path = BEST_VS_OPPONENT_SNAPSHOT_DIR / best_vs_snapshot_filename
#             if best_vs_snapshot_path.exists():
#                 logger.info(f"Found 'best-vs-opponent' snapshot for RL Agent to use against stage '{natural_resume_stage_id}': {best_vs_snapshot_path}")
#                 try:
#                     rl_player_agent.action_model.load_state_dict(torch.load(best_vs_snapshot_path, map_location=device))
#                     rl_player_agent.action_model.to(device) # Ensure model on correct device
#                     initial_stage_id_for_bm = natural_resume_stage_id # BattleManager will set this as opponent
#                     initial_self_play_iter_for_bm = natural_resume_self_play_iter # For BattleManager's opponent setup
#                     loaded_from_best_vs_opponent_snapshot = True
#                     logger.info(f"RL agent model loaded from 'best-vs-{natural_resume_stage_id}' snapshot. Will start against this stage.")
#                 except Exception as e:
#                     logger.error(f"Failed to load 'best-vs-opponent' snapshot {best_vs_snapshot_path}: {e}. Will attempt curriculum fallback.")
#             else:
#                 logger.warning(f"'best-vs-opponent' snapshot file '{best_vs_snapshot_filename}' listed in stats not found at: {best_vs_snapshot_path}")

#     # 3. Fallback: Load RL AGENT from latest CURRICULUM snapshot if "best_vs" wasn't used or failed
#     if not loaded_from_best_vs_opponent_snapshot and latest_curriculum_snapshot_iter >= 0:
#         curriculum_snapshot_to_load_agent_from = CURRICULUM_SNAPSHOT_DIR / f"self_play_snapshot_{latest_curriculum_snapshot_iter}.pt"
#         if curriculum_snapshot_to_load_agent_from.exists():
#             logger.info(f"Loading RL agent model from latest curriculum snapshot: {curriculum_snapshot_to_load_agent_from}")
#             try:
#                 rl_player_agent.action_model.load_state_dict(torch.load(curriculum_snapshot_to_load_agent_from, map_location=device))
#                 rl_player_agent.action_model.to(device) # Ensure model on correct device
#                 initial_stage_id_for_bm = natural_resume_stage_id # Opponent stage remains the natural resume point
#                 initial_self_play_iter_for_bm = natural_resume_self_play_iter
#                 logger.info(f"RL agent model loaded from curriculum snapshot iter {latest_curriculum_snapshot_iter}. Initial opponent stage: '{initial_stage_id_for_bm}'.")
#             except Exception as e:
#                 logger.error(f"Failed to load RL agent from curriculum snapshot {curriculum_snapshot_to_load_agent_from}: {e}. Agent starts fresh, opponent stage '{initial_stage_id_for_bm}'.")
#                 # Agent starts fresh, but opponent determined by natural_resume_stage_id is still targeted if not STAGE_RANDOM
#         else:
#              logger.error(f"Curriculum snapshot file for agent ({curriculum_snapshot_to_load_agent_from}) unexpectedly missing. Agent starts fresh, opponent stage '{initial_stage_id_for_bm}'.")
#              # Agent starts fresh

#     # If initial_stage_id_for_bm is still STAGE_RANDOM, it means agent is fresh and opponent is RandomPlayer
#     if initial_stage_id_for_bm == STAGE_RANDOM and not loaded_from_best_vs_opponent_snapshot and latest_curriculum_snapshot_iter < 0 :
#          logger.info("No snapshots found for agent or specified opponent. RL agent starts fresh model against RandomPlayer.")
#          initial_self_play_iter_for_bm = 0 # Ensure iter is 0 for RandomPlayer stage

#     logger.info(f"RL Player configured. Allowing time for connection...")
#     await asyncio.sleep(0.75); username_log = getattr(rl_player_agent, 'username', 'Not set/Default'); logger.info(f"RL Player username: {username_log}.")

#     trainer = PokemonRLTrainer(player=rl_player_agent, learning_rate=settings.LEARNING_RATE, gamma=settings.GAMMA,gae_lambda=settings.GAE_LAMBDA, clip_ratio=settings.CLIP_RATIO,value_coef=settings.VALUE_COEF, entropy_coef=settings.ENTROPY_COEF,max_grad_norm=settings.MAX_GRAD_NORM, win_bonus=settings.REWARD_VICTORY_FACTOR,loss_penalty=-settings.REWARD_VICTORY_FACTOR, device=device,n_steps=BATCH_SIZE, batch_size=BATCH_SIZE, n_epochs=settings.PPO_EPOCHS)
#     battle_manager = BattleManager(rl_player_agent, initial_stage_id=initial_stage_id_for_bm, initial_self_play_iteration=initial_self_play_iter_for_bm)

#     wins_current_stage_eval = 0; battles_current_stage_eval = 0

#     logger.info(f"Main: Starting training for {NUM_EPISODES} training steps...")
#     try:
#         for training_step in range(NUM_EPISODES):
#             current_stage_log = battle_manager.current_stage_id # Current opponent stage
#             opponent_type_log = type(battle_manager.opponent_player).__name__ if battle_manager.opponent_player else "None"
#             logger.info(f"--- Training Step {training_step + 1}/{NUM_EPISODES} (Current Stage: {current_stage_log}, Opponent: {opponent_type_log}) ---")
#             step_start_time = asyncio.get_event_loop().time()

#             if (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0):
#                 stats_were_reset_this_eval_cycle = False
#                 if battles_current_stage_eval > 0:
#                     win_rate = wins_current_stage_eval / battles_current_stage_eval
#                     logger.info(f"Main: Eval (End of Step {training_step}): Win Rate vs {opponent_type_log} (Stage: {current_stage_log}) is {win_rate:.2%} ({wins_current_stage_eval}/{battles_current_stage_eval} wins).")

#                     # 0. Update "Best-vs-Opponent" if current win_rate is a new high for this stage
#                     if win_rate > BEST_VS_OPPONENT_MIN_WIN_RATE:
#                         current_best_for_stage = opponent_specific_best_stats.get(current_stage_log, {}).get('best_win_rate', 0.0)
#                         if win_rate > current_best_for_stage:
#                             logger.info(f"New best win rate ({win_rate:.2%}) against stage '{current_stage_log}' (previously {current_best_for_stage:.2%}). Saving agent snapshot.")
#                             best_vs_opp_filename = get_best_vs_opponent_snapshot_filename(current_stage_log)
#                             best_vs_opp_path = BEST_VS_OPPONENT_SNAPSHOT_DIR / best_vs_opp_filename
#                             torch.save(rl_player_agent.action_model.state_dict(), best_vs_opp_path)
#                             opponent_specific_best_stats[current_stage_log] = {
#                                 'best_win_rate': win_rate,
#                                 'snapshot_filename': best_vs_opp_filename,
#                                 'timestamp': datetime.now().isoformat()
#                             }
#                             save_opponent_specific_best_stats(opponent_specific_best_stats)
#                             logger.info(f"Saved new best-vs-opponent snapshot to {best_vs_opp_path}")

#                     # 1. Rebase Logic (if applicable for self-play stages)
#                     action_taken_this_eval_period = False
#                     if battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX):
#                         if win_rate <= REBASE_WIN_RATE_THRESHOLD:
#                             logger.warning(f"Win rate {win_rate:.2%} against snapshot {battle_manager.self_play_iteration_count} is <= {REBASE_WIN_RATE_THRESHOLD:.0%}. Rebasing RL agent.")
#                             snapshot_path_for_rebase = battle_manager._get_curriculum_snapshot_path(battle_manager.self_play_iteration_count) # Rebase from opponent's model
#                             if battle_manager._load_model_from_path(snapshot_path_for_rebase, rl_player_agent.action_model): # Load into main agent
#                                 logger.info("RL Agent rebased from opponent's curriculum snapshot. Optimizer state should ideally be reset.")
#                                 trainer.optimizer = torch.optim.Adam(rl_player_agent.action_model.parameters(), lr=settings.LEARNING_RATE)

#                                 stats_were_reset_this_eval_cycle = True
#                                 action_taken_this_eval_period = True
#                             else:
#                                 logger.error(f"Rebase failed. Curriculum snapshot {snapshot_path_for_rebase} not found or failed to load!")
#                         elif win_rate >= WIN_PERCENTAGE_THRESHOLD: # Check for advancement only if not rebased
#                             _, stats_reset_by_advance = await battle_manager.advance_stage_if_ready(win_rate)
#                             if stats_reset_by_advance: stats_were_reset_this_eval_cycle = True
#                             action_taken_this_eval_period = True
#                     # 2. Advance Logic (for Random or Heuristic stages, or if Self-Play didn't rebase and meets threshold)
#                     elif (battle_manager.current_stage_id == STAGE_RANDOM or battle_manager.current_stage_id == STAGE_HEURISTIC) and win_rate >= WIN_PERCENTAGE_THRESHOLD:
#                         _, stats_reset_by_advance = await battle_manager.advance_stage_if_ready(win_rate)
#                         if stats_reset_by_advance: stats_were_reset_this_eval_cycle = True
#                         action_taken_this_eval_period = True

#                     if not action_taken_this_eval_period:
#                          logger.info(f"Win rate {win_rate:.2%} is between rebase/advance thresholds or no action defined for current stage. Continuing.")
#                 else:
#                     logger.info("Main: Stage evaluation: No battles in this period.")

#                 # Reset stats for the next evaluation period
#                 if stats_were_reset_this_eval_cycle or battles_current_stage_eval == 0 :
#                     logger.info("Main: Evaluation stats for current stage opponent are being reset due to action or no battles.")
#                 elif (training_step > 0) and (training_step % EPISODES_PER_TIER_EVAL == 0) and not stats_were_reset_this_eval_cycle :
#                     logger.info("Main: End of eval period, no advancement or rebase. Resetting stats for next period against current opponent.")
#                 wins_current_stage_eval = 0
#                 battles_current_stage_eval = 0


#             if not battle_manager.opponent_player:
#                 logger.error("Main: CRITICAL - No opponent set. Skipping step."); await asyncio.sleep(5); continue

#             # --- BATTLE PHASE ---
#             logger.info(f"Main: Initiating {MAX_CONCURRENT_BATTLES} battles against {type(battle_manager.opponent_player).__name__}...")
#             try:
#                 await rl_player_agent.battle_against(battle_manager.opponent_player, n_battles=MAX_CONCURRENT_BATTLES)
#                 await asyncio.sleep(1.0) # Allow battles to formally start
#             except Exception as e:
#                 logger.exception(f"Main: Failed to initiate battles: {e}"); continue

#             active_battles = set(rl_player_agent.battles.keys())
#             if not active_battles: logger.warning("Main: No battles started after battle_against call.")
#             else:
#                 logger.info(f"Main: Started {len(active_battles)} battles. Waiting for completion...")
#                 battles_finished_this_loop = 0
#                 loop_start_time = asyncio.get_event_loop().time() # Timeout for this specific battle wait loop
#                 while active_battles:
#                     if asyncio.get_event_loop().time() - loop_start_time > STEP_TIMEOUT: # Check against loop_start_time
#                         logger.warning(f"Main: Battle phase timeout ({STEP_TIMEOUT}s). {len(active_battles)} battles remaining in this step."); active_battles.clear(); break
#                     for battle_tag in list(active_battles): # Iterate over a copy
#                         battle = rl_player_agent.battles.get(battle_tag)
#                         if not battle: active_battles.discard(battle_tag); continue # Should not happen if logic is correct
#                         if battle.finished:
#                             active_battles.discard(battle_tag); battles_finished_this_loop += 1
#                             battles_current_stage_eval += 1
#                             if battle.won: wins_current_stage_eval += 1
#                     if active_battles: await asyncio.sleep(0.5) # Small delay before checking again
#                 logger.info(f"Main: {battles_finished_this_loop} battles finished this step's loop.")

#             # --- DATA PROCESSING PHASE ---
#             logger.info("Main: Processing battle data...")
#             completed_battles_snapshot = {k:v for k,v in rl_player_agent.battles.items() if v.finished} # Process only finished
#             total_rewards_for_step, trajectories_processed_in_step = [], 0
#             for battle_tag, battle_obj in completed_battles_snapshot.items():
#                 # battle_obj is already confirmed finished from above
#                 try:
#                     trajectory = trainer.process_battle_experience(battle_obj)
#                     if trajectory:
#                         trainer.rollout_buffer.add_trajectory(trajectory)
#                         total_reward_for_battle = sum(trajectory.rewards)
#                         total_rewards_for_step.append(total_reward_for_battle)
#                         trajectories_processed_in_step += 1
#                         winner = "rl_player" if battle_obj.won else ("opponent" if battle_obj.lost else "draw")
#                         battle_manager.battle_logger.end_battle(battle_tag, total_reward_for_battle, winner, battle_obj.turn)
#                 except Exception as err: logger.exception(f"Main: Error processing battle {battle_tag}: {err}")

#             if trajectories_processed_in_step > 0:
#                 avg_reward = sum(total_rewards_for_step)/trajectories_processed_in_step
#                 logger.info(f"Main: Step {training_step+1} Data Summary: Avg reward {avg_reward:.2f} from {trajectories_processed_in_step} trajectories.")
#             else: logger.info(f"Main: Step {training_step+1}: No new trajectories processed from completed battles this step.")


#             # --- TRAINING PHASE ---
#             if trainer.should_update():
#                 logger.info(f"Main: Updating policy (Buffer size: {len(trainer.rollout_buffer)})...")
#                 try:
#                     trainer.update_policy()
#                     logger.info("Main: Policy update completed.")
#                     # Refresh opponent if policy updated against specific non-advancing stages
#                     if battle_manager.current_stage_id == STAGE_HEURISTIC or \
#                        (battle_manager.current_stage_id.startswith(STAGE_SELF_PLAY_PREFIX) and \
#                         battle_manager.self_play_iteration_count == MAX_SELF_PLAY_ITERATIONS -1 and # Last self-play opponent
#                         not battle_manager.current_stage_id == STAGE_HEURISTIC): # Ensure it's not already heuristic
#                         logger.info(f"Main: Policy updated while facing '{battle_manager.current_stage_id}'. Refreshing opponent instance.")
#                         await battle_manager.advance_stage_if_ready(1.0) # Use 1.0 to force refresh of current stage
#                 except Exception as err: logger.exception(f"Main: Error during policy update: {err}")
#             else: logger.info(f"Main: Not enough data for policy update (Buffer: {len(trainer.rollout_buffer)}, Needed: {trainer.n_steps})")

#             # Clear battle objects for the next step
#             rl_player_agent.battles.clear()
#             if hasattr(rl_player_agent, 'battle_data'): rl_player_agent.battle_data.clear() # If this attribute exists

#             # General checkpoint saving
#             if (training_step + 1) % SAVE_INTERVAL == 0:
#                 main_chk_path = CHECKPOINT_DIR / f"rl_agent_step_{training_step + 1}.pt"
#                 trainer.save_checkpoint(str(main_chk_path)); logger.info(f"Main: RL Agent Checkpoint saved: {main_chk_path}")
#             await asyncio.sleep(0.1)

#     except KeyboardInterrupt: logger.info("Main: Training interrupted by user.")
#     except Exception as e: logger.exception(f"Main: An unexpected error occurred during training: {e}")
#     finally:
#         logger.info("Main: Starting cleanup...")
#         try:
#             async def safe_stop_player(player, player_name_desc):
#                 if player and hasattr(player, 'stop_listening'):
#                     stop_func = player.stop_listening
#                     logger.info(f"Main: Attempting to stop {player_name_desc}...")
#                     if asyncio.iscoroutinefunction(stop_func): await stop_func(force=True)
#                     else: stop_func(force=True)
#                     logger.info(f"Main: {player_name_desc} stop action performed.")

#             await safe_stop_player(rl_player_agent, f"RL Player {getattr(rl_player_agent, 'username', '')}")
#             if battle_manager and battle_manager.opponent_player: # Check if battle_manager itself is initialized
#                 await safe_stop_player(battle_manager.opponent_player, f"Opponent {type(battle_manager.opponent_player).__name__}")

#             logger.info("Main: Cleanup completed.")
#         except Exception as err: logger.exception(f"Main: Error during cleanup: {err}")

# if __name__ == "__main__":
#     LOGS_DIR.mkdir(exist_ok=True)
#     try:
#         asyncio.run(main())
#     except KeyboardInterrupt: logger.info("Script stopped by user.")
#     except Exception as e: logger.exception("Unhandled error in __main__ execution")
