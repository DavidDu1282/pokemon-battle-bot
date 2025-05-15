import pytest
import torch
from unittest.mock import Mock, patch
from poke_env.environment.battle import Battle
from poke_env.environment.pokemon import Pokemon
from poke_env.environment.status import Status
from poke_env.environment.effect import Effect

from pokemon_aipokemon_ai.utils.input_processor import GameStateInputProcessor
from pokemon_ai import config

class TestGameStateInputProcessorEdgeCases:
    @pytest.fixture
    def processor(self):
        return GameStateInputProcessor(
            d_model=config.D_MODEL,
            max_seq_len=config.MAX_SEQ_LEN
        )

    def test_pokemon_with_status_effects(self, processor):
        """Test processing Pokemon with various status conditions and effects."""
        pokemon = Mock(spec=Pokemon)
        pokemon.species = "pikachu"
        pokemon.pokemondb_forme = None
        pokemon.current_hp_fraction = 0.5
        pokemon.level = 100
        pokemon.base_stats = {"hp": 35, "atk": 55, "def": 40, "spa": 50, "spd": 50, "spe": 90}
        pokemon.stats = {"hp": 274, "atk": 229, "def": 196, "spa": 218, "spd": 218, "spe": 306}
        pokemon.boosts = {"atk": 1, "def": -1, "spa": 0, "spd": 0, "spe": 2, "accuracy": 0, "evasion": 0}
        pokemon.status = Status.BRN  # Burned status
        pokemon.item = "leftovers"
        pokemon.ability = "static"
        pokemon.type_1 = "electric"
        pokemon.type_2 = None
        pokemon.gender = None
        pokemon.moves = {
            "thunderbolt": Mock(id="thunderbolt", current_pp=15, max_pp=15),
            "quickattack": Mock(id="quickattack", current_pp=30, max_pp=30)
        }
        pokemon.effects = {Effect.CONFUSION, Effect.LEECH_SEED}  # Multiple effects

        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        
        # Check status encoding
        assert features["status_id"] > 0  # Should not be the padding/unknown ID
        
        # Check boost normalization
        boosts = features["boosts_normalized"]
        assert len(boosts) == len(config.BOOST_ORDER)
        atk_idx = config.BOOST_ORDER.index("atk")
        def_idx = config.BOOST_ORDER.index("def")
        spe_idx = config.BOOST_ORDER.index("spe")
        assert boosts[atk_idx] > 0.5  # +1 should be > 0.5 when normalized
        assert boosts[def_idx] < 0.5  # -1 should be < 0.5 when normalized
        assert boosts[spe_idx] > boosts[atk_idx]  # +2 should be > +1
        
        # Check effect flags
        assert features["effect_confused"] == 1.0
        assert features["effect_leech_seed_active"] == 1.0

    def test_partial_move_information(self, processor):
        """Test processing Pokemon with incomplete move information."""
        pokemon = Mock(spec=Pokemon)
        pokemon.species = "gengar"
        pokemon.pokemondb_forme = None
        pokemon.current_hp_fraction = 1.0
        pokemon.level = 100
        pokemon.base_stats = {"hp": 60, "atk": 65, "def": 60, "spa": 130, "spd": 75, "spe": 110}
        pokemon.stats = {"hp": 261, "atk": 166, "def": 156, "spa": 311, "spd": 186, "spe": 256}
        pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        pokemon.status = None
        pokemon.item = None
        pokemon.ability = None
        pokemon.type_1 = "ghost"
        pokemon.type_2 = "poison"
        pokemon.gender = None
        pokemon.effects = set()
        
        # Only two moves known
        pokemon.moves = {
            "shadowball": Mock(id="shadowball", current_pp=8, max_pp=15),
            "sludgebomb": Mock(id="sludgebomb", current_pp=10, max_pp=10)
        }
        
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        
        # Check PP fractions
        pp_fractions = features["pp_fractions"]
        assert len(pp_fractions) == 4  # Should still be length 4
        assert pp_fractions[0] == 8/15  # shadowball
        assert pp_fractions[1] == 1.0   # sludgebomb
        assert pp_fractions[2] == 0.0   # padding
        assert pp_fractions[3] == 0.0   # padding

    def test_dynamax_pokemon(self, processor):
        """Test processing a Dynamaxed Pokemon."""
        pokemon = Mock(spec=Pokemon)
        pokemon.species = "tyranitar"
        pokemon.pokemondb_forme = None
        pokemon.current_hp_fraction = 1.0
        pokemon.level = 100
        pokemon.base_stats = {"hp": 100, "atk": 134, "def": 110, "spa": 95, "spd": 100, "spe": 61}
        pokemon.stats = {"hp": 341, "atk": 317, "def": 256, "spa": 226, "spd": 236, "spe": 158}
        pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        pokemon.status = None
        pokemon.item = "choiceband"
        pokemon.ability = "sandstream"
        pokemon.type_1 = "rock"
        pokemon.type_2 = "dark"
        pokemon.gender = None
        pokemon.moves = {
            "stoneedge": Mock(id="stoneedge", current_pp=8, max_pp=8),
            "crunch": Mock(id="crunch", current_pp=15, max_pp=15),
            "earthquake": Mock(id="earthquake", current_pp=10, max_pp=10),
            "dragondance": Mock(id="dragondance", current_pp=20, max_pp=20)
        }
        pokemon.effects = {Effect.DYNAMAX}

        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        
        # Check Dynamax flag
        assert features["effect_is_dynamaxed"] == 1.0

    def test_perish_song_countdown(self, processor):
        """Test processing Pokemon with Perish Song countdown."""
        pokemon = Mock(spec=Pokemon)
        pokemon.species = "lapras" # Simplified for brevity, add other attrs as in create_mock_bench_pokemon if needed by full extraction
        pokemon.pokemondb_forme = None
        pokemon.current_hp_fraction = 1.0
        pokemon.level = 100
        pokemon.base_stats = {"hp": 130, "atk": 85, "def": 80, "spa": 85, "spd": 95, "spe": 60}
        pokemon.stats = {"hp": 200, "atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100} # Generic
        pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        pokemon.status = None
        pokemon.item = None
        pokemon.ability = None
        pokemon.type_1 = "water"
        pokemon.type_2 = "ice"
        pokemon.gender = None
        pokemon.moves = {}
        pokemon.effects = {Effect.PERISH3}  # Starting perish count
        
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        assert features["effect_perish_song_turns_norm"] == 3.0 / config.MAX_PERISH_SONG_TURNS
        
        # Test countdown
        pokemon.effects = {Effect.PERISH2}
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        assert features["effect_perish_song_turns_norm"] == 2.0 / config.MAX_PERISH_SONG_TURNS
        
        pokemon.effects = {Effect.PERISH1}
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        assert features["effect_perish_song_turns_norm"] == 1.0 / config.MAX_PERISH_SONG_TURNS
        
        pokemon.effects = {Effect.PERISH0}
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        assert features["effect_perish_song_turns_norm"] == 0.0

    def test_protean_type_change(self, processor):
        """Test processing Pokemon with type changes (e.g., from Protean ability)."""
        pokemon = Mock(spec=Pokemon)
        pokemon.species = "greninja"
        pokemon.pokemondb_forme = None
        pokemon.current_hp_fraction = 1.0
        pokemon.level = 100
        pokemon.base_stats = {"hp": 72, "atk": 95, "def": 67, "spa": 103, "spd": 71, "spe": 122}
        pokemon.stats = {"hp": 200, "atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100} # Generic
        pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        pokemon.status = None
        pokemon.item = None
        pokemon.ability = "protean"
        pokemon.type_1 = "water" # Original types
        pokemon.type_2 = "dark"
        pokemon.gender = None
        pokemon.moves = {}
        pokemon.effects = {Effect.TYPECHANGE}  # Indicates type has been changed
        
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=False)
        assert features["effect_type_changed"] == 1.0

    def test_partially_revealed_opponent(self, processor):
        """Test processing an opponent Pokemon with only partially revealed information."""
        pokemon = Mock(spec=Pokemon)
        pokemon.species = "ditto"  # Only species known
        pokemon.pokemondb_forme = None
        pokemon.current_hp_fraction = 0.75
        pokemon.level = 100  # Usually known
        pokemon.base_stats = {"hp": 48, "atk": 48, "def": 48, "spa": 48, "spd": 48, "spe": 48}
        pokemon.stats = {"hp": 240, "atk": 137, "def": 137, "spa": 137, "spd": 137, "spe": 137}
        pokemon.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
        pokemon.status = None
        pokemon.item = None  # Unknown
        pokemon.ability = None  # Unknown
        pokemon.type_1 = "normal"
        pokemon.type_2 = None
        pokemon.gender = None
        pokemon.moves = {}  # No moves known yet
        pokemon.effects = set() # Crucial for iteration
        
        features = processor._extract_pokemon_features(pokemon, is_active=True, is_opponent=True)
        
        # Check that unknown values are properly padded
        assert features["item_id"] == config.PADDING_IDX
        assert features["ability_id"] == config.PADDING_IDX
        assert all(features["pp_fractions"][i] == 0.0 for i in range(4))

    def test_max_team_size_overflow(self, processor):
        """Test handling of teams larger than MAX_TEAM_SIZE (should never happen in practice)."""
        battle = Mock(spec=Battle)
        
        # Create a helper for mock Pokemon similar to the one in test_input_pipeline.py
        def create_full_mock_pokemon(species_name):
            pkmn = Mock(spec=Pokemon)
            pkmn.species = species_name
            pkmn.pokemondb_forme = None
            pkmn.current_hp_fraction = 1.0
            pkmn.level = 100
            pkmn.base_stats = {"hp": 70, "atk": 70, "def": 70, "spa": 70, "spd": 70, "spe": 70}
            pkmn.stats = {"hp": 200, "atk": 100, "def": 100, "spa": 100, "spd": 100, "spe": 100}
            pkmn.boosts = {"atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0, "accuracy": 0, "evasion": 0}
            pkmn.status = None
            pkmn.item = None
            pkmn.ability = None
            pkmn.type_1 = "normal"
            pkmn.type_2 = None
            pkmn.moves = {}
            pkmn.effects = set()
            pkmn.gender = None
            return pkmn

        # Mock active Pokemon and opponent active Pokemon adequately
        battle.active_pokemon = create_full_mock_pokemon("active_p1")
        battle.opponent_active_pokemon = create_full_mock_pokemon("active_p2")

        # Create a team with more than MAX_TEAM_SIZE Pokemon
        battle.team = {
            f"pokemon{i}": create_full_mock_pokemon(f"species{i}")
            for i in range(config.MAX_TEAM_SIZE + 2)
        }
        # Ensure the active_pokemon is also in the team for consistency if logic relies on it
        battle.team[battle.active_pokemon.species] = battle.active_pokemon

        # Mock opponent team, side conditions, field, weather, request_json minimally
        battle.opponent_team = {battle.opponent_active_pokemon.species: battle.opponent_active_pokemon}
        battle.side_conditions = {}
        battle.opponent_side_conditions = {}
        battle.field = {}
        battle.weather = {}
        battle.request_json = {"active":[{"moves":[]}], "side": {"pokemon": []}} # Minimal request
        
        # The processor should still produce a valid output without crashing
        output = processor(battle)
        assert output.shape == (1, config.MAX_SEQ_LEN, config.D_MODEL) 