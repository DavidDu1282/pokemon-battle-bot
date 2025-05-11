# pokemon_ai/example.py
import torch
import json # To load example game state if stored in JSON

# Import the main processor and constants
from .input_pipeline import GameStateInputProcessor
from .config import D_MODEL, MAX_SEQ_LEN, MAX_TEAM_SIZE

def get_dummy_game_state() -> dict:
    """
    Creates a simplified, placeholder game state dictionary.
    Replace this with actual game state data loading (e.g., from a file or simulator).
    The structure MUST match what _extract_features in GameStateInputProcessor expects.
    Keys correspond to the expected features for each processor.
    Features should ideally be tensors of the correct dtype.
    """
    state = {
        # --- Player 1 Side ---
        'p1_active_pokemon_features': {
            'species_id': torch.tensor([6]),    # Charizard
            'ability_id': torch.tensor([66]),   # Blaze
            'item_id': torch.tensor([267]),     # Charcoal
            'types': torch.tensor([2, 9]),      # Fire, Flying
            'hp_perc': torch.tensor([0.85]),
            'status': torch.tensor([0]),        # OK
            'stats': torch.tensor([78, 84, 78, 109, 85, 100], dtype=torch.float), # Base stats
            'boosts': torch.tensor([6, 6, 6, 6, 6, 6]), # Neutral boosts (0 mapped to 6)
            'moves': torch.tensor([10, 92, 247, 53]), # Flamethrower, Toxic, Shadow Ball, Flare Blitz
            'revealed': torch.tensor([1]),      # True
            'terastallized': torch.tensor([0]), # False
            # Active-specific (optional, based on PokemonProcessor)
            'active': torch.tensor([1]),
            'last_move_id': torch.tensor([10]), # Hypothetical last move used
            'turn': torch.tensor([5]),          # Hypothetical turn number
        },
        'p1_bench_pokemon_features': [
            # Pokemon 2 (Pikachu)
            {'species_id': torch.tensor([25]), 'moves': torch.tensor([85, 528]), 'hp_perc': torch.tensor([1.0]), 'revealed': torch.tensor([1]), 'status': torch.tensor([0]), 'active': torch.tensor([0])},
            # Pokemon 3 (Snorlax) - Partially revealed
            {'species_id': torch.tensor([143]), 'moves': torch.tensor([0, 0]), 'hp_perc': torch.tensor([0.6]), 'revealed': torch.tensor([1]), 'status': torch.tensor([1]), 'active': torch.tensor([0])}, # Status = Sleep
            # Pokemon 4 (Gengar) - Not revealed
            {'species_id': torch.tensor([94]), 'moves': torch.tensor([0, 0]), 'hp_perc': torch.tensor([1.0]), 'revealed': torch.tensor([0]), 'status': torch.tensor([0]), 'active': torch.tensor([0])},
            # Empty Slot 5
            {},
            # Empty Slot 6
            {},
        :MAX_TEAM_SIZE - 1], # Ensure correct length even if we define more/less above

        # --- Player 2 Side (Opponent) ---
        # Assume less information is known about the opponent
        'p2_active_pokemon_features': {
            'species_id': torch.tensor([130]), # Gyarados
            'ability_id': torch.tensor([0]),   # Unknown ability (placeholder index)
            'item_id': torch.tensor([0]),      # Unknown item
            'types': torch.tensor([10, 9]),    # Water, Flying (usually known)
            'hp_perc': torch.tensor([0.7]),
            'status': torch.tensor([0]),       # OK
            'stats': torch.tensor([95, 125, 79, 60, 100, 81], dtype=torch.float), # Base stats (might be known)
            'boosts': torch.tensor([6, 7, 6, 6, 6, 6]), # +1 Attack boost
            'moves': torch.tensor([0, 0, 0, 0]), # Moves unknown initially
            'revealed': torch.tensor([1]),     # True (it's active)
            'terastallized': torch.tensor([1]),# True (opponent terastallized)
            'tera_type': torch.tensor([1]),    # Normal tera type (index 1)
            'active': torch.tensor([1]),
            'last_move_id': torch.tensor([56]),# Waterfall (maybe observed)
            'turn': torch.tensor([5]),
        },
        'p2_bench_pokemon_features': [
            # Only reveal species if seen before
            {'species_id': torch.tensor([149]), 'hp_perc': torch.tensor([1.0]), 'revealed': torch.tensor([0]), 'active': torch.tensor([0])}, # Dragonite, not revealed
            {}, # Empty / Unknown slot
            {}, # Empty / Unknown slot
            {}, # Empty / Unknown slot
            {}, # Empty / Unknown slot
        ][:MAX_TEAM_SIZE - 1], # Ensure correct length

        # --- Side Conditions ---
        'p1_side_conditions': {
            'stealth_rock': torch.tensor([1]), # Active
            'spikes_level': torch.tensor([0]), # Inactive
            'toxic_spikes_level': torch.tensor([2]), # 2 layers active
            'sticky_web': torch.tensor([0]),
            'tailwind_turns': torch.tensor([0]),
            'reflect_turns': torch.tensor([3]), # 3 turns left
            'light_screen_turns': torch.tensor([0]),
            'aurora_veil_turns': torch.tensor([0]),
            # Add others as needed (safeguard, mist, etc.)
        },
        'p2_side_conditions': {
            'stealth_rock': torch.tensor([0]),
            'spikes_level': torch.tensor([1]), # 1 layer active
            'toxic_spikes_level': torch.tensor([0]),
            'sticky_web': torch.tensor([1]), # Active
            'tailwind_turns': torch.tensor([2]), # 2 turns left
            'reflect_turns': torch.tensor([0]),
            'light_screen_turns': torch.tensor([0]),
            'aurora_veil_turns': torch.tensor([0]),
        },

        # --- Field Conditions ---
        'field_conditions': {
            'terrain': torch.tensor([0]),       # No terrain
            'weather': torch.tensor([3]),       # Sandstorm (index 3)
            'weather_turns': torch.tensor([2]), # 2 turns left
            'gravity_turns': torch.tensor([0]),
            'trick_room_turns': torch.tensor([4]),# 4 turns left
            # Add others (wonder room, magic room, etc.)
        },

        # --- Request Info (Simplified) ---
        # This part is crucial and depends heavily on what the agent needs to decide.
        # Example: Active pokemon needs to choose a move or switch.
        'request_info': {
            # Indicate the type of decision required (move, switch, etc.) - Can use embeddings
            'request_type': torch.tensor([0]), # 0 = move/switch decision expected
            'active_pokemon_index': torch.tensor([0]), # Index of the active Pokemon in the team list [0-5
            'can_mega_evolve': torch.tensor([0]),
            'can_ultra_burst': torch.tensor([0]),
            'can_terastallize': torch.tensor([1]), # Player 1 can still terastallize
            'can_dynamax': torch.tensor([0]), # Assume no dynamax in this format
            'wait': torch.tensor([0]), # Is the game waiting for opponent?
            # Move-specific info (only relevant if 'request_type' indicates move choice)
            'available_moves': [ # List of available moves for the active Pokemon
                {'move_id': torch.tensor([10]), 'pp': torch.tensor([10]), 'max_pp': torch.tensor([15]), 'target': torch.tensor([0]), 'disabled': torch.tensor([0])}, # Flamethrower
                {'move_id': torch.tensor([92]), 'pp': torch.tensor([8]), 'max_pp': torch.tensor([10]), 'target': torch.tensor([0]), 'disabled': torch.tensor([0])}, # Toxic
                {'move_id': torch.tensor([247]), 'pp': torch.tensor([15]), 'max_pp': torch.tensor([15]), 'target': torch.tensor([0]), 'disabled': torch.tensor([1])}, # Shadow Ball (disabled)
                {'move_id': torch.tensor([53]), 'pp': torch.tensor([15]), 'max_pp': torch.tensor([15]), 'target': torch.tensor([0]), 'disabled': torch.tensor([0])}, # Flare Blitz
            ],
             # Switch-specific info (only relevant if 'request_type' indicates switch choice)
            'available_switches': [ # List of available Pokemon to switch to (indices 0-5)
                torch.tensor([1]), # Pikachu index
                torch.tensor([2]), # Snorlax index
                # Gengar index 3 might be excluded if not revealed or fainted etc.
                # Needs logic based on game rules.
            ],
            'force_switch': torch.tensor([0]), # Is a switch mandatory?
            'trapped': torch.tensor([0]),      # Is the active Pokemon trapped?
        }
    }
    return state

if __name__ == "__main__":
    # --- Configuration ---
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # --- Instantiate Processor ---
    # Use constants defined in constants.py
    input_processor = GameStateInputProcessor(d_model=D_MODEL, max_seq_len=MAX_SEQ_LEN)
    input_processor.to(device) # Move the processor's parameters to the chosen device
    input_processor.eval() # Set to evaluation mode if not training

    # --- Get Sample Data ---
    # In a real scenario, load this from your simulator or dataset
    sample_game_state = get_dummy_game_state()
    # Optional: Save/Load sample state for consistency
    # with open("sample_state.json", "w") as f:
    #     # Need a way to serialize tensors if using JSON
    #     json.dump(sample_game_state, f, indent=2)
    # with open("sample_state.json", "r") as f:
    #     sample_game_state = json.load(f) # Need deserialization for tensors

    # --- Process the Game State ---
    print("\nProcessing sample game state...")
    with torch.no_grad(): # Disable gradient calculation for inference
        # The forward method handles moving the final tensor to the correct device
        processed_sequence = input_processor(sample_game_state, device=device)

    # --- Inspect the Output ---
    print("\n--- Output ---")
    print(f"Output tensor shape: {processed_sequence.shape}")
    # Expected shape: [batch_size, max_seq_len, d_model] -> [1, MAX_SEQ_LEN, D_MODEL]

    # You can inspect specific parts of the sequence:
    # The sequence order is defined by _define_token_structure in GameStateInputProcessor
    # Example: Get the embedding for Player 1's active Pokemon (first token)
    p1_active_embedding = processed_sequence[0, 0, :]
    print(f"\nEmbedding for P1 Active Pokemon (first {min(10, D_MODEL)} dims):")
    print(p1_active_embedding[:10])

    # Example: Get the embedding for the first bench Pokemon of Player 1 (second token)
    # Check MAX_TEAM_SIZE to ensure there *is* a bench slot
    if MAX_TEAM_SIZE > 1:
        p1_bench1_embedding = processed_sequence[0, 1, :]
        print(f"\nEmbedding for P1 Bench Pokemon 1 (first {min(10, D_MODEL)} dims):")
        print(p1_bench1_embedding[:10])

    # Example: Get the embedding for the padding tokens (last tokens)
    # Find the start index of padding based on the structure definition
    structure = input_processor._define_token_structure()
    pad_start_index = sum(count for name, count in structure if name != 'pad')
    if pad_start_index < MAX_SEQ_LEN:
        pad_embedding = processed_sequence[0, pad_start_index, :]
        print(f"\nEmbedding for first Padding Token (index {pad_start_index}, first {min(10, D_MODEL)} dims):")
        print(pad_embedding[:10])

    print("\nProcessing complete. The output tensor is ready for input into a Transformer model.")