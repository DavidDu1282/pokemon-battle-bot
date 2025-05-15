import pytest
import torch
from unittest.mock import Mock, patch
from poke_env.environment.battle import Battle
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.side_condition import SideCondition
from poke_env.environment.field import Field
from poke_env.environment.weather import Weather

from pokemon_aipokemon_ai.utils.input_processor import GameStateInputProcessor
from pokemon_ai.processors.modular_feature_processor import ModularFeatureProcessor
from pokemon_ai import config
from pokemon_ai import utils

class TestInputPipelineIntegration:
    @pytest.fixture
    def battle_state(self):
        """Create a complex battle state that exercises all processors."""
        battle = Mock(spec=Battle)
        
        # Active Pokemon with various features
        battle.active_pokemon = Mock(spec=Pokemon)
        battle.active_pokemon.species = "charizard"
        battle.active_pokemon.pokemondb_forme = None
        battle.active_pokemon.current_hp_fraction = 0.8
        battle.active_pokemon.level = 100
        battle.active_pokemon.base_stats = {"hp": 78, "atk": 84, "def": 78, "spa": 109, "spd": 85, "spe": 100}
        battle.active_pokemon.stats = {"hp": 289, "atk": 193, "def": 183, "spa": 276, "spd": 197, "spe": 236}
        battle.active_pokemon.boosts = {"atk": 1, "def": 0, "spa": 2, "spd": 0, "spe": -1, "accuracy": 0, "evasion": 0}
        battle.active_pokemon.status = None
        battle.active_pokemon.item = "charizardite-y"
        battle.active_pokemon.ability = "blaze"
        battle.active_pokemon.type_1 = "fire"
        battle.active_pokemon.type_2 = "flying"
        battle.active_pokemon.moves = {
            "flamethrower": Mock(id="flamethrower", current_pp=15, max_pp=15),
            "airslash": Mock(id="airslash", current_pp=15, max_pp=15),
            "dragonpulse": Mock(id="dragonpulse", current_pp=10, max_pp=10),
            "roost": Mock(id="roost", current_pp=10, max_pp=10)
        }
        battle.active_pokemon.effects = set()
        battle.active_pokemon.gender = "MALE"
        
        # Opponent active Pokemon
        battle.opponent_active_pokemon = Mock(spec=Pokemon)
        battle.opponent_active_pokemon.species = "venusaur"
        battle.opponent_active_pokemon.pokemondb_forme = None
        battle.opponent_active_pokemon.current_hp_fraction = 0.9
        battle.opponent_active_pokemon.level = 100
        battle.opponent_active_pokemon.base_stats = {"hp": 80, "atk": 82, "def": 83, "spa": 100, "spd": 100, "spe": 80}
        battle.opponent_active_pokemon.stats = {"hp": 300, "atk": 190, "def": 190, "spa": 236, "spd": 236, "spe": 190}
        battle.opponent_active_pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        battle.opponent_active_pokemon.status = None
        battle.opponent_active_pokemon.item = "venusaurite"
        battle.opponent_active_pokemon.ability = "overgrow"
        battle.opponent_active_pokemon.type_1 = "grass"
        battle.opponent_active_pokemon.type_2 = "poison"
        battle.opponent_active_pokemon.moves = {
            "solarbeam": Mock(id="solarbeam", current_pp=8, max_pp=8),
            "sludgebomb": Mock(id="sludgebomb", current_pp=10, max_pp=10),
            "earthquake": Mock(id="earthquake", current_pp=10, max_pp=10),
            "synthesis": Mock(id="synthesis", current_pp=5, max_pp=5)
        }
        battle.opponent_active_pokemon.effects = set()
        battle.opponent_active_pokemon.gender = "FEMALE"
        
        # Team Pokemon
        battle.team = {
            "charizard": battle.active_pokemon,
            "venusaur": Mock(spec=Pokemon),
            "blastoise": Mock(spec=Pokemon),
            "pikachu": Mock(spec=Pokemon),
            "snorlax": Mock(spec=Pokemon),
            "dragonite": Mock(spec=Pokemon)
        }
        
        # Set up team Pokemon with proper string values
        for species, pokemon in battle.team.items():
            if pokemon != battle.active_pokemon:
                pokemon.species = species
                pokemon.pokemondb_forme = None
                pokemon.current_hp_fraction = 1.0
                pokemon.level = 100
                pokemon.base_stats = {"hp": 80, "atk": 80, "def": 80, "spa": 80, "spd": 80, "spe": 80}
                pokemon.stats = {"hp": 300, "atk": 190, "def": 190, "spa": 190, "spd": 190, "spe": 190}
                pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
                pokemon.status = None
                pokemon.item = None
                pokemon.ability = None
                pokemon.type_1 = "normal"
                pokemon.type_2 = None
                pokemon.moves = {}
                pokemon.effects = set()
                pokemon.gender = None
        
        # Opponent team
        battle.opponent_team = {
            "venusaur": battle.opponent_active_pokemon
        }
        
        # Side conditions with various types (binary, layers, duration)
        battle.side_conditions = {
            SideCondition.SPIKES: 2,  # Layers
            SideCondition.REFLECT: 3,  # Duration
            SideCondition.STEALTH_ROCK: True  # Binary
        }
        
        # Opponent side conditions
        battle.opponent_side_conditions = {
            SideCondition.SPIKES: 1,
            SideCondition.LIGHT_SCREEN: 4
        }
        
        # Field effects with duration
        battle.field = {
            Field.ELECTRIC_TERRAIN: 4,
            Field.TRICK_ROOM: 2
        }
        
        # Weather with duration
        battle.weather = {Weather.SUNNYDAY: 5}
        
        # Request state with various action possibilities
        battle.request_json = {
            "active": [{
                "moves": [
                    {"id": "flamethrower", "pp": 15, "maxpp": 15, "target": "normal", "disabled": False},
                    {"id": "airslash", "pp": 15, "maxpp": 15, "target": "normal", "disabled": False},
                    {"id": "dragonpulse", "pp": 10, "maxpp": 10, "target": "normal", "disabled": False},
                    {"id": "roost", "pp": 10, "maxpp": 10, "target": "self", "disabled": False}
                ],
                "canDynamax": True,
                "canMegaEvo": True,
                "canZMove": False
            }],
            "side": {
                "pokemon": [
                    {"active": True, "condition": "100/100"},
                    {"active": False, "condition": "100/100"},
                    {"active": False, "condition": "100/100"}
                ]
            }
        }
        
        return battle

    def test_end_to_end_processing(self, battle_state):
        """Test that a complete battle state is processed correctly through all components."""
        processor = GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=config.MAX_SEQ_LEN
        )
        
        # Process the battle state
        output = processor(battle_state)
        
        # Check basic output properties
        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, config.MAX_SEQ_LEN, config.D_MODEL)
        assert not torch.isnan(output).any()
        
        # Extract individual token embeddings for inspection
        active_pokemon_embedding = output[0, processor.token_structure.index(('p1_active', 1))]
        side_conditions_embedding = output[0, processor.token_structure.index(('p1_side', 1))]
        field_embedding = output[0, processor.token_structure.index(('field', 1))]
        
        # Verify embeddings have reasonable properties
        assert torch.norm(active_pokemon_embedding) > 0
        assert torch.norm(side_conditions_embedding) > 0
        assert torch.norm(field_embedding) > 0

    def test_processor_interaction(self):
        """Test that ModularFeatureProcessor components interact correctly with input pipeline."""
        # Create a minimal processor for Pokemon features
        pokemon_processor = ModularFeatureProcessor(
            d_model=64,
            entity_name="TestPokemon",
            categorical_configs=[
                {"feature_key": "species_id", "num_embeddings": utils.NUM_POKEMON_FORMS, "embedding_dim": 32},
                {"feature_key": "type1_id", "num_embeddings": utils.NUM_TYPES, "embedding_dim": 16}
            ],
            d_model_categorical=48,
            numerical_keys=["hp_fraction", "level_normalized"],
            d_model_numerical=16
        )
        
        # Create test features with consistent batch dimensions
        features = {
            "species_id": torch.tensor([[1]]),  # Shape: (1, 1)
            "type1_id": torch.tensor([[2]]),    # Shape: (1, 1)
            "hp_fraction": torch.tensor([[0.8]]),  # Shape: (1, 1)
            "level_normalized": torch.tensor([[1.0]])  # Shape: (1, 1)
        }
        
        # Process features
        output = pokemon_processor(features)
        
        # Verify output
        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, 64)  # (batch_size, d_model)
        assert not torch.isnan(output).any()

    def test_device_consistency(self, battle_state):
        """Test that all components maintain device consistency."""
        if not torch.cuda.is_available():
            pytest.skip("CUDA not available")
            
        processor = GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=config.MAX_SEQ_LEN
        )
        
        # Move processor to GPU
        processor.to('cuda')
        
        # Process battle state
        output = processor(battle_state)
        
        # Verify all output is on GPU
        assert output.device.type == 'cuda'
        
        # Verify all internal processors are on GPU
        assert next(processor.active_pokemon_processor.parameters()).device.type == 'cuda'
        assert next(processor.p1_side_processor.parameters()).device.type == 'cuda'
        assert next(processor.field_weather_processor.parameters()).device.type == 'cuda'

    def test_gradient_flow(self, battle_state):
        """Test that gradients flow properly through the entire pipeline."""
        processor = GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=config.MAX_SEQ_LEN
        )
        
        # Process battle state with gradient tracking
        output = processor(battle_state)
        
        # Create a dummy loss
        loss = output.mean()
        
        # Backpropagate
        loss.backward()
        
        # Verify gradients exist and are not None
        for name, param in processor.named_parameters():
            assert param.grad is not None, f"No gradient for {name}"
            assert not torch.isnan(param.grad).any(), f"NaN gradient for {name}"

    def test_sequence_padding(self, battle_state):
        """Test that sequence padding is handled correctly."""
        # Create a processor with a max_seq_len that allows for padding
        # Default non-pad token count is 16 for MAX_TEAM_SIZE = 6.
        # Using 20 to ensure a few padding tokens are added.
        test_max_seq_len = 20 
        processor = GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=test_max_seq_len
        )
        
        # Process battle state
        output = processor(battle_state)
        
        # Verify output shape
        assert output.shape == (1, test_max_seq_len, config.D_MODEL)
        
        # Check padding tokens
        # Calculate how many non-padding tokens are defined by the structure
        num_non_pad_tokens = 0
        for token_type, count in processor.token_structure:
            if token_type != 'pad':
                num_non_pad_tokens += count
            else:
                # This is the count of padding tokens added by _define_token_structure
                num_pad_tokens_in_structure = count
                assert num_non_pad_tokens + num_pad_tokens_in_structure == test_max_seq_len

        assert num_non_pad_tokens < test_max_seq_len, "Test setup error: max_seq_len is not larger than non-pad tokens."

        # Padding tokens should be at the end of the sequence
        padding_tokens_actual = output[0, num_non_pad_tokens:]
        assert padding_tokens_actual.shape[0] == num_pad_tokens_in_structure, \
            f"Expected {num_pad_tokens_in_structure} padding tokens, but got {padding_tokens_actual.shape[0]}"
        
        # Verify padding tokens are consistent (e.g., all zeros or a specific learned padding embedding)
        # Assuming PaddingProcessor generates a consistent embedding:
        if num_pad_tokens_in_structure > 1:
            first_padding_token_embedding = padding_tokens_actual[0]
            for i in range(1, num_pad_tokens_in_structure):
                assert torch.allclose(padding_tokens_actual[i], first_padding_token_embedding, atol=1e-6), \
                    f"Padding token at index {i} differs from the first padding token."

    def test_feature_normalization(self, battle_state):
        """Test that numerical features are properly normalized."""
        processor = GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=config.MAX_SEQ_LEN
        )
        
        # Extract features
        extracted = processor._extract_structured_features(battle_state)
        
        # Check active Pokemon numerical features
        active_features = extracted['p1_active']
        assert 0 <= active_features["hp_fraction"] <= 1
        assert 0 <= active_features["level_normalized"] <= 1
        
        # Check side condition normalization
        p1_side = extracted['p1_side']
        spikes_key = f"{config.PLAYER_SIDE_PREFIX}spikes_layers"
        assert 0 <= p1_side[spikes_key] <= 1
        
        # Check field effect normalization
        field = extracted['field']
        assert 0 <= field["field_electric_terrain_duration"] <= 1 