# pokemon_ai/scripts/train_from_replays.py
import torch
import asyncio
import logging
import json
import numpy as np
import copy
import re
from pymongo import MongoClient
from pymongo.errors import ConnectionFailure
from pathlib import Path
from datetime import datetime

from poke_env.player import Player, BattleOrder
from poke_env.environment.abstract_battle import AbstractBattle
from poke_env.environment.move import Move
from poke_env.ps_client.server_configuration import ServerConfiguration

from pokemon_ai.agents.rl_agent import TransformerRLPlayer
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.config import settings

# --- Configuration ---
MONGO_CONNECTION_STRING = "mongodb://localhost:27017/"
MONGO_DB_NAME = "pokemon_showdown"
MONGO_COLLECTION_NAME = "replays"
BATTLE_FORMAT = "gen9ou" # Specify a format for the battle simulation environment

CHECKPOINT_DIR = Path("checkpoints") / "behavioral_cloning"
CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)

LOGS_DIR = Path("logs")
LOGS_DIR.mkdir(exist_ok=True)

# --- Logging Setup ---
logger = logging.getLogger(__name__)
if not logger.hasHandlers():
    logging.basicConfig(
        level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S", handlers=[logging.StreamHandler()]
    )
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file_path = LOGS_DIR / f"bc_training_{timestamp}.log"
    file_handler = logging.FileHandler(log_file_path, mode='a')
    file_handler.setLevel(logging.DEBUG)
    file_formatter = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s (%(filename)s:%(lineno)d): %(message)s")
    file_handler.setFormatter(file_formatter)
    logging.getLogger().addHandler(file_handler)
    logging.getLogger('websockets').setLevel(logging.WARNING)
    logger.info("BC Training logging configured.")


def get_mongo_collection():
    """Establishes a connection to MongoDB and returns the collection object."""
    try:
        client = MongoClient(MONGO_CONNECTION_STRING, serverSelectionTimeoutMS=5000)
        client.admin.command('ismaster')
        logger.info("✅ Successfully connected to MongoDB.")
        db = client[MONGO_DB_NAME]
        return db[MONGO_COLLECTION_NAME]
    except ConnectionFailure as e:
        logger.error(f"❌ Could not connect to MongoDB: {e}")
        return None

def parse_replay_log(log_text: str) -> tuple[list, list]:
    """
    Parses a replay log to extract the sequence of actions for p1 and p2.
    Returns two lists of action strings.
    """
    p1_actions = {}
    p2_actions = {}
    current_turn = 0
    
    # Simple regex to sanitize move/pokemon names for commands
    def sanitize(name):
        return re.sub(r'[^a-z0-9]', '', name.lower())

    for line in log_text.split('\n'):
        parts = line.strip().split('|')
        if len(parts) < 3:
            continue

        msg_type = parts[1]
        
        if msg_type == 'turn':
            current_turn = int(parts[2])
            p1_actions.setdefault(current_turn, None)
            p2_actions.setdefault(current_turn, None)

        elif msg_type == 'move':
            player, _, move_name = parts[2:5]
            player_id = player[:2]
            action = f"move {sanitize(move_name)}"
            if player_id == 'p1':
                p1_actions[current_turn] = action
            elif player_id == 'p2':
                p2_actions[current_turn] = action

        elif msg_type == 'switch':
            player, details = parts[2:4]
            species = details.split(',')[0]
            player_id = player[:2]
            action = f"switch {sanitize(species)}"
            if player_id == 'p1':
                p1_actions[current_turn] = action
            elif player_id == 'p2':
                p2_actions[current_turn] = action
        
        elif msg_type == 'terastallize':
            player = parts[2][:2]
            if player == 'p1' and p1_actions.get(current_turn):
                p1_actions[current_turn] += " tera"
            elif player == 'p2' and p2_actions.get(current_turn):
                p2_actions[current_turn] += " tera"

    max_turn = max(p1_actions.keys()) if p1_actions else 0
    p1_action_list = [p1_actions.get(i) for i in range(1, max_turn + 1)]
    p2_action_list = [p2_actions.get(i) for i in range(1, max_turn + 1)]

    return p1_action_list, p2_action_list


def map_action_to_indices(battle: AbstractBattle, action_str: str) -> dict | None:
    """Converts an action string from the log into action indices for the model."""
    if not action_str:
        return None

    parts = action_str.split()
    action_type = parts[0]
    
    # Defaults
    action_indices = {
        "base_action": 0, "mega": 0, "z_move": 0, 
        "dynamax": 0, "tera": 1 if "tera" in parts else 0
    }

    if action_type == "move":
        move_id = parts[1]
        for i, move in enumerate(battle.available_moves):
            if sanitize(move.id) == move_id:
                action_indices["base_action"] = i
                return action_indices
        logger.warning(f"Could not find move '{move_id}' in available moves: {[m.id for m in battle.available_moves]}")
        return None # Could not map move

    elif action_type == "switch":
        switch_id = parts[1]
        for i, pkmn in enumerate(battle.available_switches):
            if sanitize(pkmn.species) == switch_id:
                action_indices["base_action"] = 4 + i
                return action_indices
        logger.warning(f"Could not find switch '{switch_id}' in available switches: {[p.species for p in battle.available_switches]}")
        return None # Could not map switch

    return None

class ReplayFollowerPlayer(Player):
    """A simple player that follows a predefined list of actions."""
    def __init__(self, actions: list, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actions = actions

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        turn = battle.turn -1
        if turn < len(self.actions):
            action_str = self.actions[turn]
            if action_str:
                return self.parse_logs_action(battle, action_str)

        return self.choose_default_move()

    def parse_logs_action(self, battle: AbstractBattle, action_str: str) -> BattleOrder:
        parts = action_str.split()
        action_type = parts[0]
        use_tera = "tera" in parts
        
        def sanitize(name):
            return re.sub(r'[^a-z0-9]', '', name.lower())

        if action_type == "move":
            move_id = parts[1]
            for move in battle.available_moves:
                if sanitize(move.id) == move_id:
                    return self.create_order(move, terastallize=use_tera)
        elif action_type == "switch":
            switch_id = parts[1]
            for pkmn in battle.available_switches:
                if sanitize(pkmn.species) == switch_id:
                    return self.create_order(pkmn)

        logger.warning(f"Turn {battle.turn}: Could not parse action '{action_str}', choosing default.")
        return self.choose_default_move()


class BehavioralCloningPlayer(TransformerRLPlayer):
    """
    An RL Player modified to follow replay actions and collect (state, action)
    pairs for behavioral cloning.
    """
    def __init__(self, actions: list, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.actions = actions
        self.battle_data_buffer = []

    def choose_move(self, battle: AbstractBattle) -> BattleOrder:
        turn = battle.turn - 1
        if turn >= len(self.actions) or not self.actions[turn]:
            return self.choose_default_move()

        # 1. Get current state and target action
        state_tensor = self.state_processor(battle, self.device)
        action_str = self.actions[turn]
        
        # 2. Convert target action to indices
        target_action_indices = map_action_to_indices(battle, action_str)

        # 3. Store the (state, action) pair if valid
        if target_action_indices:
            self.battle_data_buffer.append((state_tensor.cpu(), target_action_indices))

        # 4. Execute the action to advance the battle
        follower = ReplayFollowerPlayer(actions=self.actions) # Helper to parse action string
        return follower.parse_logs_action(battle, action_str)

    def reset_buffer(self):
        self.battle_data_buffer = []


async def main():
    """Main training loop for behavioral cloning."""
    logger.info("--- Starting Behavioral Cloning Training Script ---")
    
    # --- Setup ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")

    state_processor = GameStateInputProcessor(d_model=settings.D_MODEL, max_seq_len=settings.MAX_SEQ_LEN).to(device)
    action_model = PokemonActionTransformer(
        d_model=settings.D_MODEL, nhead=settings.N_HEAD, num_encoder_layers=settings.NUM_ENCODER_LAYERS,
        dim_feedforward=settings.DIM_FEEDFORWARD, max_seq_len=settings.MAX_SEQ_LEN,
        num_base_actions=settings.NUM_BASE_ACTIONS, num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,
        dropout=settings.DROPOUT
    ).to(device)

    # TODO: Add logic to load model from checkpoint

    optimizer = torch.optim.Adam(action_model.parameters(), lr=settings.LEARNING_RATE)
    # Using ignore_index=-1 for padding/unmappable actions
    loss_fn = torch.nn.CrossEntropyLoss(ignore_index=-1) 
    
    collection = get_mongo_collection()
    if not collection:
        return

    # --- Training Loop ---
    replays_processed = 0
    BATCH_SIZE = 32 # Number of full battles to process before a training step
    SAVE_INTERVAL = 5 # Save after this many training steps
    
    training_step = 0
    
    # Find replays that are the correct format
    # We use a regex to be flexible with format names like "[Gen 9] OU"
    query = {"formatid": {"$regex": "gen9ou", "$options": "i"}}

    while True: # Loop indefinitely or set a max
        
        batch_data = []
        logger.info("Fetching a new batch of replays...")

        replays_in_batch = 0
        # Create a cursor and iterate
        cursor = collection.find(query).skip(replays_processed)
        
        for replay in cursor:
            if replays_in_batch >= BATCH_SIZE:
                break

            p1_actions, p2_actions = parse_replay_log(replay['log'])
            
            # Skip replays that are too short or have parsing issues
            if not p1_actions or not p2_actions or len(p1_actions) < 3:
                replays_processed += 1
                continue
                
            bc_player = BehavioralCloningPlayer(
                actions=p1_actions,
                state_processor=state_processor,
                action_model=action_model,
                device=device,
                battle_format=BATTLE_FORMAT
            )
            
            opponent = ReplayFollowerPlayer(
                actions=p2_actions,
                battle_format=BATTLE_FORMAT
            )
            
            try:
                await bc_player.battle_against(opponent, n_battles=1)
                batch_data.extend(bc_player.battle_data_buffer)
                bc_player.reset_buffer()
                replays_in_batch += 1

            except Exception as e:
                logger.error(f"Error during battle simulation for replay {replay['_id']}: {e}")
            finally:
                replays_processed += 1
        
        if not batch_data:
            logger.info("No more replays found to process. Exiting.")
            break

        # --- Perform Training Step ---
        logger.info(f"Collected {len(batch_data)} state-action pairs from {replays_in_batch} replays. Performing training step.")
        
        action_model.train()
        total_loss = 0.0
        
        # Unzip batch data
        states, targets = zip(*batch_data)
        
        # Collate data into tensors
        state_tensors = torch.cat([s.to(device) for s in states])
        
        target_indices = {key: [] for key in targets[0]}
        for t in targets:
            for key, val in t.items():
                target_indices[key].append(val)
        
        target_tensors = {key: torch.tensor(val, dtype=torch.long, device=device) for key, val in target_indices.items()}

        # Get model predictions
        logits = action_model(state_tensors)
        
        # Calculate loss for each action head
        base_loss = loss_fn(logits['base_action'], target_tensors['base_action'])
        tera_loss = loss_fn(logits['tera'], target_tensors['tera'])
        # Add other gimmick losses if they are part of your model
        
        loss = base_loss + tera_loss # Sum up losses
        
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(action_model.parameters(), settings.MAX_GRAD_NORM)
        optimizer.step()
        
        logger.info(f"Training Step {training_step+1}: Loss = {loss.item():.4f}")
        training_step += 1

        if training_step % SAVE_INTERVAL == 0:
            save_path = CHECKPOINT_DIR / f"bc_model_step_{training_step}.pt"
            torch.save(action_model.state_dict(), save_path)
            logger.info(f"💾 Checkpoint saved to {save_path}")

    logger.info("--- Behavioral Cloning Training Finished ---")

if __name__ == "__main__":
    try:
        asyncio.run(main())
    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
    except Exception as e:
        logger.exception(f"An unexpected error occurred: {e}") 