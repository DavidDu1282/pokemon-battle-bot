import pytest
import torch
import numpy as np
from unittest.mock import Mock, patch
from poke_env.environment.battle import Battle
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.side_condition import SideCondition
from poke_env.environment.field import Field
from poke_env.environment.weather import Weather
from poke_env.environment.status import Status

from pokemon_aipokemon_ai.utils.input_processor import GameStateInputProcessor
from pokemon_ai import config

class TestGameStateInputProcessor:
    @pytest.fixture
    def processor(self):
        """Create a GameStateInputProcessor instance for testing."""
        return GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=config.MAX_SEQ_LEN
        )
    
    @pytest.fixture
    def mock_battle(self):
        """Create a mock battle with basic structure."""
        battle = Mock(spec=Battle)
        
        # Set up active Pokemon
        battle.active_pokemon = Mock(spec=Pokemon)
        battle.active_pokemon.species = "charizard"
        battle.active_pokemon.current_hp_fraction = 0.8
        battle.active_pokemon.level = 100
        battle.active_pokemon.base_stats = {"hp": 78, "atk": 84, "def": 78, "spa": 109, "spd": 85, "spe": 100}
        battle.active_pokemon.stats = {"hp": 289, "atk": 193, "def": 183, "spa": 276, "spd": 197, "spe": 236}
        battle.active_pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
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
        
        # Set up opponent's active Pokemon
        battle.opponent_active_pokemon = Mock(spec=Pokemon)
        battle.opponent_active_pokemon.species = "blastoise"
        battle.opponent_active_pokemon.current_hp_fraction = 1.0
        battle.opponent_active_pokemon.level = 100
        battle.opponent_active_pokemon.base_stats = {"hp": 79, "atk": 83, "def": 100, "spa": 85, "spd": 105, "spe": 78}
        battle.opponent_active_pokemon.stats = {"hp": 292, "atk": 192, "def": 236, "spa": 198, "spd": 246, "spe": 184}
        battle.opponent_active_pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        battle.opponent_active_pokemon.status = None
        battle.opponent_active_pokemon.item = None  # Unknown
        battle.opponent_active_pokemon.ability = None  # Unknown
        battle.opponent_active_pokemon.type_1 = "water"
        battle.opponent_active_pokemon.type_2 = None
        battle.opponent_active_pokemon.moves = {}  # Unknown
        battle.opponent_active_pokemon.effects = set()
        
        # Set up team information
        # Basic mock for bench Pokemon, ensuring all necessary attributes are present
        def create_mock_bench_pokemon(species_name):
            pkmn = Mock(spec=Pokemon)
            pkmn.species = species_name
            pkmn.pokemondb_forme = None
            pkmn.current_hp_fraction = 1.0
            pkmn.level = 100
            pkmn.base_stats = {"hp": 70, "atk": 70, "def": 70, "spa": 70, "spd": 70, "spe": 70} # Generic stats
            pkmn.stats = {"hp": 200, "atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100} # Generic stats
            pkmn.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
            pkmn.status = None
            pkmn.item = None
            pkmn.ability = None
            pkmn.type_1 = "normal" # Generic type
            pkmn.type_2 = None
            pkmn.moves = {} # Bench Pokemon moves often unknown initially
            pkmn.effects = set() # Must be an iterable
            pkmn.gender = None # Or a specific mock gender if needed for tests
            return pkmn

        battle.team = {
            "venusaur": create_mock_bench_pokemon("venusaur"),
            "charizard": battle.active_pokemon,  # Reference to active
            "dragonite": create_mock_bench_pokemon("dragonite")
        }
        
        battle.opponent_team = {
            "blastoise": battle.opponent_active_pokemon,  # Reference to active
            "alakazam": create_mock_bench_pokemon("alakazam")
        }
        
        # Set up side conditions
        battle.side_conditions = {}
        battle.opponent_side_conditions = {SideCondition.SPIKES: 1}
        
        # Set up field and weather
        battle.weather = {}
        battle.field = {Field.ELECTRIC_TERRAIN: 4}  # 4 turns remaining
        
        # Set up request information (for available actions)
        battle.request_json = {
            "active": [{
                "moves": [
                    {"id": "flamethrower", "pp": 15, "maxpp": 15, "target": "normal", "disabled": False},
                    {"id": "airslash", "pp": 15, "maxpp": 15, "target": "normal", "disabled": False},
                    {"id": "dragonpulse", "pp": 10, "maxpp": 10, "target": "normal", "disabled": False},
                    {"id": "roost", "pp": 10, "maxpp": 10, "target": "self", "disabled": False}
                ],
                "canDynamax": True,
                "canMegaEvo": True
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

    def test_processor_initialization(self, processor):
        """Test that the processor initializes with correct dimensions."""
        assert processor.d_model == config.D_MODEL
        assert processor.max_seq_len == config.MAX_SEQ_LEN
        
        # Check that all required processors are initialized
        assert processor.active_pokemon_processor is not None
        assert processor.opponent_active_pokemon_processor is not None
        assert processor.bench_pokemon_processor is not None
        assert processor.opponent_bench_pokemon_processor is not None
        assert processor.p1_side_processor is not None
        assert processor.p2_side_processor is not None
        assert processor.field_weather_processor is not None
        assert processor.request_processor is not None
        assert processor.pad_processor is not None

    def test_extract_pokemon_features(self, processor, mock_battle):
        """Test extraction of Pokemon features."""
        # Test active Pokemon feature extraction
        active_features = processor._extract_pokemon_features(
            mock_battle.active_pokemon, 
            is_active=True, 
            is_opponent=False
        )
        
        # Check categorical features
        assert "pokemon_form_id" in active_features
        assert "item_id" in active_features
        assert "ability_id" in active_features
        assert "type1_id" in active_features
        assert "type2_id" in active_features
        
        # Check numerical features
        assert "hp_fraction" in active_features
        assert abs(active_features["hp_fraction"] - 0.8) < 1e-6
        assert "level_normalized" in active_features
        assert abs(active_features["level_normalized"] - 1.0) < 1e-6
        
        # Check move-related features
        assert "pp_fractions" in active_features
        assert len(active_features["pp_fractions"]) == 4
        assert all(0 <= pp <= 1 for pp in active_features["pp_fractions"])
        
        # Test bench Pokemon feature extraction
        bench_features = processor._extract_pokemon_features(
            mock_battle.team["venusaur"],
            is_active=False,
            is_opponent=False
        )
        
        # Bench Pokemon should now have PP information (as a list of zeros)
        assert "pp_fractions" in bench_features
        assert bench_features["pp_fractions"] == [0.0, 0.0, 0.0, 0.0]
        
        # Test None Pokemon (empty bench slot)
        empty_features = processor._extract_pokemon_features(
            None,
            is_active=False,
            is_opponent=False
        )
        assert all(v == config.PADDING_IDX for k, v in empty_features.items() if k.endswith('_id'))
        for key, value in empty_features.items():
            if key.endswith('_id'):
                assert isinstance(value, int)
            elif key in ["stats_normalized", "boosts_normalized", "pp_fractions"]:
                assert isinstance(value, list)
                assert all(isinstance(x, float) for x in value)
            else: # Scalar numerical features
                assert isinstance(value, float)

    def test_extract_side_features(self, processor, mock_battle):
        """Test extraction of side condition features."""
        # Test player side
        p1_features = processor._extract_side_features(
            mock_battle.side_conditions,
            opponent_side=False
        )
        assert all(k.startswith(config.PLAYER_SIDE_PREFIX) for k in p1_features.keys())
        
        # Test opponent side with spikes
        p2_features = processor._extract_side_features(
            mock_battle.opponent_side_conditions,
            opponent_side=True
        )
        assert all(k.startswith(config.OPPONENT_SIDE_PREFIX) for k in p2_features.keys())
        spikes_key = f"{config.OPPONENT_SIDE_PREFIX}spikes_layers"
        assert spikes_key in p2_features
        assert p2_features[spikes_key] == 1/config.MAX_LAYERS_SPIKES

    def test_extract_field_weather_features(self, processor, mock_battle):
        """Test extraction of field and weather features."""
        features = processor._extract_field_weather_features(mock_battle)
        
        # Check electric terrain
        assert features["field_electric_terrain_active"] == 1.0
        assert features["field_electric_terrain_duration"] == 4/config.MAX_FIELD_EFFECT_DURATION
        
        # Check weather (none active)
        assert features["active_weather_id"] == 0  # Assuming 0 is the ID for no weather
        assert features["current_weather_duration_normalized"] == 0.0

    def test_extract_request_features(self, processor, mock_battle):
        """Test extraction of request features."""
        features = processor._extract_request_features(mock_battle)
        
        # Check available actions
        assert features["request_can_mega_evolve"] == 1.0
        assert features["request_can_dynamax"] == 1.0
        assert features["request_num_available_moves"] == 1.0  # All 4 moves available
        assert features["request_num_available_switches"] == 0.4  # 2 available switches / 5 max bench

    def test_forward_pass(self, processor, mock_battle):
        """Test the complete forward pass of the processor."""
        output = processor(mock_battle)
        
        # Check output dimensions
        assert isinstance(output, torch.Tensor)
        assert output.shape == (1, config.MAX_SEQ_LEN, config.D_MODEL)
        
        # Check that output is on the correct device
        assert output.device == next(processor.parameters()).device
        
        # Check that output contains no NaN values
        assert not torch.isnan(output).any()
        
        # Check that output magnitudes are reasonable
        assert torch.abs(output).mean() > 0  # Not all zeros
        assert torch.abs(output).max() < 100  # Not exploding values

    def test_device_handling(self, processor, mock_battle):
        """Test that the processor handles different devices correctly."""
        if torch.cuda.is_available():
            processor.to('cuda')
            output = processor(mock_battle)
            assert output.device.type == 'cuda'
        
        processor.to('cpu')
        output = processor(mock_battle)
        assert output.device.type == 'cpu'

    # def test_error_handling(self, processor):
    #     """Test that the processor handles invalid inputs appropriately."""
    #     with pytest.raises(AttributeError):
    #         processor(None)  # Should raise error for None battle
        
    #     with pytest.raises(AttributeError):
    #         processor(Mock())  # Should raise error for invalid battle object 