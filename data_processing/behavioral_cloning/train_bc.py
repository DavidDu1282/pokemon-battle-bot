#!/usr/bin/env python3
"""
Behavioral Cloning Training Script
"""
import logging
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset, random_split
from pathlib import Path
import sys
import json
from datetime import datetime
import os
import random

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from data_processing.replay_downloader.utils import get_mongo_collection
from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.models.behavioral_cloning import BehavioralCloningModel
from pokemon_ai.config import settings

# --- Logging Setup ---
log_dir = project_root / 'logs' / 'bc_training'
log_dir.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    force=True,
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(log_dir / f'training_{datetime.now().strftime("%Y%m%d_%H%M%S")}.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# --- Helper Function ---
def _get_action_options(state_dict: dict, perspective: str) -> tuple[list[str], list[str]]:
    """Extracts the ordered move and switch options from a state dictionary."""
    player_state = state_dict.get(f'{perspective}_state') or {}
    
    # Extract the 4 shuffled moves from the active Pokémon.
    moves = []
    active_pokemon = player_state.get('active_pokemon')
    if active_pokemon:
        moves = active_pokemon.get('moves', [])
    
    # Extract the 5 shuffled bench Pokémon species.
    bench_species = [
        p.get('species', '<PAD>') for p in player_state.get('bench', [])
    ]
    
    return moves, bench_species

# --- Dataset Class ---
class BCDatasetFromLogs(Dataset):
    def __init__(self, state_action_pairs):
        self.state_action_pairs = state_action_pairs

    def __len__(self):
        return len(self.state_action_pairs)

    def __getitem__(self, idx):
        state_obj, action_dict, perspective = self.state_action_pairs[idx]
        
        # The .to_dict() call on the state object handles all internal shuffling
        # and padding for moves and the bench, as defined in the parser.
        state_dict = state_obj.to_dict()

        # Get the ordered list of possible moves and switches for this state.
        moves, bench_species = _get_action_options(state_dict, perspective)
        
        # Determine the action index by searching in the ordered lists.
        action_idx = 0 # Default to move_1
        try:
            action_type = action_dict.get('type')
            if action_type == 'move':
                move_name = action_dict.get('move', '').lower().replace('-', '').replace(' ', '')
                normalized_moves = [m.lower().replace('-', '').replace(' ', '') for m in moves]
                action_idx = normalized_moves.index(move_name)
            elif action_type in ['switch', 'tera']:
                target_species = action_dict.get('species', '').lower().replace('-', '').replace(' ', '')
                normalized_bench = [s.lower().replace('-', '').replace(' ', '') for s in bench_species]
                action_idx = normalized_bench.index(target_species) + 4
        except (ValueError, IndexError) as e:
            # Fallback if the action isn't found in the options (e.g. Struggle, data mismatch)
            action_type = action_dict.get('type')
            if action_type == 'move':
                normalized_moves = [m.lower().replace('-', '').replace(' ', '') for m in moves]
                logger.warning(
                    f"Move lookup failed for item {idx}: {action_dict}. "
                    f"Could not find '{action_dict.get('move')}' in available moves: {moves} "
                    f"(normalized: {normalized_moves}). Error: {e}. Defaulting index."
                )
            elif action_type in ['switch', 'tera']:
                normalized_bench = [s.lower().replace('-', '').replace(' ', '') for s in bench_species]
                player_state = state_dict.get(f'{perspective}_state', {})
                logger.warning(
                    f"Switch lookup failed for item {idx}: {action_dict}. "
                    f"Could not find '{action_dict.get('species')}' in available bench species: {bench_species} "
                    f"(normalized: {normalized_bench}). Error: {e}.\n"
                    f"Full Player State for perspective '{perspective}': {json.dumps(player_state, indent=2)}"
                )
            else:
                logger.warning(f"Action lookup failed for item {idx}: {action_dict}. Error: {e}. Defaulting index.")
            
            if action_type == 'move':
                action_idx = hash(action_dict.get('move', '')) % 4
            else:
                action_idx = (hash(action_dict.get('species', '')) % 5) + 4
            
        return {'state': state_dict, 'action_idx': action_idx, 'perspective': perspective}


def collate_fn(batch):
    """Custom collate function to handle batching of state dictionaries."""
    # batch is a list of dictionaries: [{'state': {...}, 'action_idx': x}, ...]
    
    # Keep states as a list of dictionaries
    states = [item['state'] for item in batch]
    
    # Stack action indices into a tensor
    action_indices = torch.tensor([item['action_idx'] for item in batch], dtype=torch.long)
    
    perspectives = [item['perspective'] for item in batch]
    
    return {'state': states, 'action_idx': action_indices, 'perspective': perspectives}

def log_detailed_sample(state, true_action_idx, pred_logits, perspective, logger):
    """Logs a detailed breakdown of a single prediction sample."""
    
    action_map = {
        0: "move_1", 1: "move_2", 2: "move_3", 3: "move_4",
        4: "switch_1", 5: "switch_2", 6: "switch_3", 7: "switch_4", 8: "switch_5"
    }
    
    # --- Log Input State with more detail (options) ---
    p1_state_raw = state.get('p1_state')
    p2_state_raw = state.get('p2_state')
    field_state_raw = state.get('field_state')

    if p1_state_raw is None:
        logger.warning(f"Sample for perspective '{perspective}' has a null 'p1_state'.")
    if p2_state_raw is None:
        logger.warning(f"Sample for perspective '{perspective}' has a null 'p2_state'.")
    if field_state_raw is None:
        logger.warning(f"Sample for perspective '{perspective}' has a null 'field_state'.")

    p1_state = p1_state_raw or {}
    p2_state = p2_state_raw or {}
    field_state = field_state_raw or {}

    p1_active = p1_state.get('active_pokemon', {}).get('species', 'N/A')
    p2_active = p2_state.get('active_pokemon', {}).get('species', 'N/A')
    turn = field_state.get('turn', 'N/A')

    # Use the helper to get the canonical list of options for this state.
    active_moves_order, bench_order = _get_action_options(state, perspective)

    state_summary = {
        "turn": turn,
        "p1_active": p1_active,
        "active_moves_order": active_moves_order,
        "bench_order": bench_order,
        "p2_active": p2_active,
        "p2_bench_count": len([p for p in p2_state.get('bench', []) if p.get('hp', 0) > 0])
    }

    logger.info("  " + "-"*20 + " Detailed Sample " + "-"*20)
    logger.info(f"  Input State Summary: {json.dumps(state_summary)}")
    
    # --- Build slot -> option mapping ---
    slot_option_map = {}

    #  Moves (indices 0-3)
    for slot_i in range(4):
        move_name = active_moves_order[slot_i] if slot_i < len(active_moves_order) else "<PAD>"
        slot_option_map[f"move_{slot_i+1}"] = move_name

    #  Switches (indices 4-8)
    for switch_i in range(5):
        species_name = bench_order[switch_i] if switch_i < len(bench_order) else "<PAD>"
        slot_option_map[f"switch_{switch_i+1}"] = species_name

    # --- Log Ground Truth ---
    true_action_str = action_map.get(true_action_idx, "Unknown")
    logger.info(f"  Ground Truth Action: {true_action_str} (Slot: {true_action_idx})")

    # --- Print slot mapping ---
    logger.info("  Slot Mapping (what each slot represents *in this sample*):")
    for slot_label in [f"move_{i}" for i in range(1,5)]:
        logger.info(f"    {slot_label:<9}: {slot_option_map[slot_label]}")
    for slot_label in [f"switch_{i}" for i in range(1,6)]:
        logger.info(f"    {slot_label:<9}: {slot_option_map[slot_label]}")

    # --- Log Output Distribution (all 9 slots) ---
    probs = torch.softmax(pred_logits, dim=0)
    logger.info("  Model probabilities for each slot:")
    for idx in range(9):
        label = action_map[idx]
        logger.info(f"    {label:<9} (Slot {idx}) | P = {probs[idx]:.4f}")
    logger.info("  " + "-"*57)


# --- Main Training Functions ---
def load_and_parse_data(limit=1000):
    logger.info("Connecting to MongoDB to load and parse replays...")
    collection = get_mongo_collection()
    if collection is None:
        raise ConnectionError("Failed to connect to MongoDB.")
    
    logger.info("Attempting to query the database for replays...")
    for handler in logging.getLogger().handlers:
        handler.flush()
        
    replay_docs = collection.find({"log": {"$exists": True, "$ne": None}}).limit(limit)
    
    # The find operation is lazy, so we need to trigger it to see if it hangs.
    # We can do this by getting the first document or converting to a list.
    replay_list = list(replay_docs)
    logger.info(f"Database query finished. Found {len(replay_list)} replay documents.")
    for handler in logging.getLogger().handlers:
        handler.flush()

    all_state_action_pairs = []
    processed_count = 0
    for doc in replay_list:
        try:
            log = doc['log']
            parsed_data = parse_replay_to_perspective_datasets(log)
            p1_data = parsed_data.get('p1_perspective', [])
            p2_data = parsed_data.get('p2_perspective', [])
            # Extend with a tuple that includes the perspective
            all_state_action_pairs.extend([(s, a, 'p1') for s, a in p1_data])
            all_state_action_pairs.extend([(s, a, 'p2') for s, a in p2_data])
            processed_count += 1
        except Exception as e:
            logger.warning(f"Failed to parse replay {doc.get('_id', 'N/A')}: {e}")
            
    logger.info(f"Parsed {processed_count} replays, yielding {len(all_state_action_pairs)} state-action pairs.")
    return all_state_action_pairs

def main():
    try:
        logger.info("--- Starting Behavioral Cloning Training ---")
        
        # --- Configuration ---
        config = {
            'data_limit': 100,
            'checkpoint_dir': project_root / 'checkpoints' / 'bc_training',
            'd_model': settings.D_MODEL,
            'nhead': settings.N_HEAD,
            'num_encoder_layers': settings.NUM_ENCODER_LAYERS,
            'dim_feedforward': settings.DIM_FEEDFORWARD,
            'max_seq_len': settings.MAX_SEQ_LEN,
            'num_base_actions': 9, # 4 moves + 5 switches
            # --- Debugging Config Overrides ---
            # Reduce batch size so that each training step corresponds to a single sample;
            # this makes it straightforward to log *every* sample as requested.
            'batch_size': 100,
            'learning_rate': 1e-4,
            'num_epochs': 500,
            'validation_split': 0.15,
            'save_every': 5,
            # With batch_size = 1 we can simply log every batch to achieve per-sample logging
            'log_every': 100,
            'device': torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        }
        config['checkpoint_dir'].mkdir(parents=True, exist_ok=True)
        logger.info(f"Using device: {config['device']}")

        # --- Data Loading and Processing ---
        state_action_pairs = load_and_parse_data(limit=config['data_limit'])
        if not state_action_pairs:
            logger.error("No data was loaded. Aborting training.")
            return

        # Initialize converter
        # The processor doesn't need to be on the device yet
        temp_processor = GameStateInputProcessor(d_model=config['d_model'], max_seq_len=config['max_seq_len'])

        # Create dataset
        full_dataset = BCDatasetFromLogs(state_action_pairs)
        
        # Split dataset
        val_size = int(len(full_dataset) * config['validation_split'])
        train_size = len(full_dataset) - val_size
        train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
        
        train_loader = DataLoader(train_dataset, batch_size=config['batch_size'], shuffle=True, collate_fn=collate_fn)
        val_loader = DataLoader(val_dataset, batch_size=config['batch_size'], collate_fn=collate_fn)
        
        logger.info(f"Dataset created: {len(train_dataset)} training, {len(val_dataset)} validation samples.")

        # --- Model, Optimizer, and Loss ---
        model = BehavioralCloningModel(
            d_model=config['d_model'],
            nhead=config['nhead'],
            num_encoder_layers=config['num_encoder_layers'],
            dim_feedforward=config['dim_feedforward'],
            max_seq_len=config['max_seq_len'],
            output_dim=config['num_base_actions']
        ).to(config['device'])
        
        optimizer = torch.optim.Adam(model.parameters(), lr=config['learning_rate'])
        loss_fn = nn.CrossEntropyLoss()

        # --- Training Loop ---
        logger.info("Starting training loop...")
        for epoch in range(config['num_epochs']):
            # Training
            model.train()
            train_loss, train_acc = 0, 0
            running_loss, running_acc = 0, 0
            
            for i, batch in enumerate(train_loader):
                states = batch['state']
                true_actions = batch['action_idx'].to(config['device'])
                
                optimizer.zero_grad()
                
                pred_logits = model(states)
                
                loss = loss_fn(pred_logits, true_actions)
                loss.backward()
                optimizer.step()
                
                batch_loss = loss.item()
                batch_acc = (pred_logits.argmax(1) == true_actions).sum().item()
                
                train_loss += batch_loss
                train_acc += batch_acc
                running_loss += batch_loss
                running_acc += batch_acc

                # --- Per-sample logging ---
                for s_idx in range(len(states)):
                    log_detailed_sample(
                        state=states[s_idx],
                        true_action_idx=true_actions[s_idx].item(),
                        pred_logits=pred_logits[s_idx],
                        perspective=batch['perspective'][s_idx],
                        logger=logger
                    )

                if (i + 1) % config['log_every'] == 0:
                    avg_running_loss = running_loss / (config['log_every'] * config['batch_size'])
                    avg_running_acc = running_acc / (config['log_every'] * config['batch_size'])
                    logger.info(f"  [Epoch {epoch+1}, Batch {i+1}] | "
                                f"Avg. Train Loss (last {config['log_every']} batches): {avg_running_loss:.4f}, "
                                f"Avg. Train Acc: {avg_running_acc:.4f}")
                    running_loss, running_acc = 0, 0
                    for handler in logging.getLogger().handlers:
                        handler.flush()

            train_loss /= len(train_dataset)
            train_acc /= len(train_dataset)

            # Validation
            model.eval()
            val_loss, val_acc = 0, 0
            last_val_batch = None
            with torch.no_grad():
                for batch in val_loader:
                    states = batch['state']
                    true_actions = batch['action_idx'].to(config['device'])
                    
                    pred_logits = model(states)

                    loss = loss_fn(pred_logits, true_actions)
                    val_loss += loss.item()
                    val_acc += (pred_logits.argmax(1) == true_actions).sum().item()
                    
                    # Per-sample validation logging
                    for s_idx in range(len(batch['state'])):
                        log_detailed_sample(
                            state=batch['state'][s_idx],
                            true_action_idx=batch['action_idx'][s_idx].item(),
                            pred_logits=pred_logits[s_idx],
                            perspective=batch['perspective'][s_idx],
                            logger=logger
                        )

                    last_val_batch = batch # Keep track of the last batch

            val_loss /= len(val_loader)
            val_acc /= len(val_dataset)
            
            logger.info(f"Epoch {epoch+1}/{config['num_epochs']} | "
                        f"Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} | "
                        f"Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}")

            # Detailed logging for one sample from the last validation batch
            if last_val_batch:
                log_detailed_sample(
                    state=last_val_batch['state'][0],
                    true_action_idx=last_val_batch['action_idx'][0].item(),
                    pred_logits=pred_logits[0], # Use logits from the last batch
                    perspective=last_val_batch['perspective'][0],
                    logger=logger
                )
            
            # Explicitly flush logs at the end of each epoch to see live updates
            for handler in logging.getLogger().handlers:
                handler.flush()
            
            # Save checkpoint
            if (epoch + 1) % config['save_every'] == 0:
                checkpoint_path = config['checkpoint_dir'] / f'bc_model_epoch_{epoch+1}.pt'
                torch.save(model.state_dict(), checkpoint_path)
                logger.info(f"Saved checkpoint to {checkpoint_path}")

        logger.info("Training finished!")
        
    except KeyboardInterrupt:
        logger.info("Training interrupted by user.")
    except Exception as e:
        logger.error(f"An unexpected error occurred: {e}", exc_info=True)
    finally:
        logger.info("Flushing log buffers and shutting down.")
        logging.shutdown()

if __name__ == "__main__":
    main() 