import torch
import json
import os
import sys
from typing import Dict, Any

# Add the project root to the Python path
project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if project_root not in sys.path:
    sys.path.append(project_root)

# Correct imports for the new workflow
from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from data_processing.replay_downloader.utils import get_mongo_collection
from pokemon_ai.models.behavioral_cloning import BehavioralCloningModel
from pokemon_ai.processors.input_processor import GameStateInputProcessor
# No longer importing ActionVocabulary as it's not a class
# from data_processing.behavioral_cloning.dataset import ActionVocabulary

def format_action_to_string(action_dict: Dict[str, Any]) -> str:
    """Converts an action dictionary to a standardized string key for the vocabulary."""
    action_type = action_dict.get("type")
    if action_type == "move":
        return f"move_{action_dict['move']}"
    elif action_type == "switch":
        return f"switch_{action_dict['species']}"
    elif action_type == "tera":
        # In BC, tera is often part of a move action, but we can handle it standalone if needed
        return f"tera_{action_dict['species']}"
    return "<UNK>"

def test_pipeline():
    """
    Tests the full data pipeline from a raw MongoDB log to a model forward pass.
    """
    # --- 1. Load a Raw Replay from MongoDB ---
    print("Connecting to MongoDB to fetch a raw replay...")
    collection = get_mongo_collection()
    if collection is None:
        print("Test failed: Could not connect to MongoDB.")
        return
        
    # Fetch one replay document that has a log
    replay_doc = collection.find_one({"log": {"$exists": True, "$ne": None}})
    if not replay_doc:
        print("Test failed: No replays with logs found in the database.")
        return
        
    log = replay_doc['log']
    print(f"Successfully fetched replay: {replay_doc.get('_id', 'N/A')}")

    # --- 2. Parse the Replay On-the-Fly ---
    print("Parsing replay log with the latest parser...")
    parsed_datasets = parse_replay_to_perspective_datasets(log)
    p1_perspective = parsed_datasets.get('p1_perspective')

    if not p1_perspective:
        print("Test failed: No decision points found in the replay for p1.")
        return

    # Get the first state-action pair for testing
    state_obj, action_dict = p1_perspective[0]
    state_dict = state_obj.to_dict() # Convert the state object to a dictionary

    print(f"\n--- Extracted State-Action Pair (P1, Decision 1) ---")
    p1_name = state_dict.get('p1_state', {}).get('player_name', 'N/A')
    p1_active = state_dict.get('p1_state', {}).get('active', 'N/A')
    p2_active = state_dict.get('p2_state', {}).get('active', 'N/A')
    
    print(f"State Summary:")
    print(f"  - Player: {p1_name}")
    print(f"  - Active Pokemon: {p1_active}")
    print(f"  - Opponent Active: {p2_active}")
    print(f"Action: {action_dict}")
    print("----------------------------------------------------\n")

    # --- 3. Initialize Model and Vocabulary ---
    # Load action vocabulary (which is a JSON file, not a class)
    vocab_path = os.path.join(project_root, 'checkpoints', 'bc_training', 'action_vocab.json')
    if not os.path.exists(vocab_path):
         print(f"Vocabulary not found at {vocab_path}. Please run training first to generate it.")
         # As a fallback for testing, create a dummy vocab
         action_vocab = {"<PAD>": 0, "<UNK>": 1, "move_Tackle": 2, "switch_Pikachu": 3}
    else:
        with open(vocab_path, 'r') as f:
            action_vocab = json.load(f)

    # Create reverse mapping for convenience
    id_to_action_vocab = {v: k for k, v in action_vocab.items()}
    
    print(f"Loaded action vocabulary with {len(action_vocab)} actions.")

    # Instantiate the full Behavioral Cloning model
    print("Initializing Behavioral Cloning Model...")
    # These parameters should ideally be loaded from a config
    # For this test, we'll use some default values from settings
    from pokemon_ai.config import settings
    
    model = BehavioralCloningModel(
        d_model=settings.D_MODEL,
        nhead=settings.N_HEAD,
        num_encoder_layers=settings.NUM_ENCODER_LAYERS,
        dim_feedforward=settings.DIM_FEEDFORWARD,
        output_dim=len(action_vocab),
        max_seq_len=settings.MAX_SEQ_LEN
    )
    model.eval() # Set model to evaluation mode

    # --- 4. Process State and Action ---
    # The model's forward pass internally handles the GameStateInputProcessor
    print("Processing state through the model's input processor...")
    
    # The model's forward pass takes the raw state dictionary.
    # The state_dict is already in the correct dictionary format.
    state_for_model = state_dict

    # Get the ground-truth action ID
    action_str = format_action_to_string(action_dict)
    action_id = action_vocab.get(action_str, action_vocab.get("<UNK>", 1)) # Default to <UNK>
    action_tensor = torch.tensor([action_id], dtype=torch.long)
    print(f"Ground truth action mapped to ID: {action_id} ({action_str})")

    # --- 5. Perform a Forward Pass ---
    print("\n--- Performing Forward Pass ---")
    with torch.no_grad():
        # The model's forward pass handles everything.
        # We pass the raw dictionary, which is then processed internally.
        output_logits = model(state_for_model)

    print(f"Model Output Logits Shape: {output_logits.shape}") # Expected: [1, vocab_size]

    # --- 6. Analyze the Output ---
    predicted_action_id = torch.argmax(output_logits, dim=1).item()
    predicted_action_str = id_to_action_vocab.get(predicted_action_id, "ID_NOT_FOUND")

    print("\n--- Validation Results ---")
    print(f"Ground Truth Action: '{action_str}' (ID: {action_id})")
    print(f"Predicted Action:    '{predicted_action_str}' (ID: {predicted_action_id})")
    
    if predicted_action_id == action_id:
        print("\n✅ Test Passed: Predicted action matches ground truth.")
    else:
        print("\n⚠️ Test Note: Predicted action does not match ground truth. This is expected without training.")

    print("\nPipeline test completed successfully. The components are connected correctly.")


if __name__ == '__main__':
    test_pipeline() 