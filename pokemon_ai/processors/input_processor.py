# pokemon_ai/utils/input_pipeline.py
import torch
import torch.nn as nn
from typing import Dict, Any, List, Tuple, Optional, Union

from poke_env.battle.battle import Battle
from poke_env.battle.pokemon import Pokemon
from poke_env.battle.status import Status
from poke_env.battle.field import Field
from poke_env.battle.weather import Weather
from poke_env.battle.side_condition import SideCondition as PokeEnvSideCondition
from poke_env.battle.effect import Effect

# Import components from other modules within the package
from pokemon_ai.utils.features_extractor import _extract_structured_features
from pokemon_ai.utils.features_extractor import extract_features_unified
from pokemon_ai.utils.damage_calculator import damage_calculator
from pokemon_ai.processors.modular_feature_processor import ModularFeatureProcessor
from pokemon_ai.processors.padding_processor import PaddingProcessor
from pokemon_ai.models.positional_encoding import PositionalEncoding
from pokemon_ai.utils import utils
from pokemon_ai.config import settings
from pokemon_ai.processors.categorical_processor import CategoricalProcessor


class GameStateInputProcessor(nn.Module):
    """
    Orchestrates the processing of a raw game state dictionary into a fixed-size
    tensor sequence suitable for transformer input.
    """
    def __init__(self, d_model: int = settings.D_MODEL, max_seq_len: int = settings.MAX_SEQ_LEN):
        super().__init__()
        self.d_model = d_model
        self.max_seq_len = max_seq_len # Max length of the output sequence

        self.dmg_calc = damage_calculator()
        # --- Instantiate Processors for each token type ---
        # Active Pokemon (different processing might be needed vs bench)

        ## WE STILL NEED EFFECTS, STATS, STAT STAGE CHANGES, ETC FOR THE ACTIVE POKEMON ##
        pokemon_categorical_configs = [
            {"feature_key": "pokemon_form_id", "num_embeddings": utils.NUM_POKEMON_FORMS, "embedding_dim": settings.POKEMON_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            {"feature_key": "item_id", "num_embeddings": utils.NUM_ITEMS, "embedding_dim": settings.ITEM_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            {"feature_key": "ability_id", "num_embeddings": utils.NUM_ABILITIES, "embedding_dim": settings.ABILITY_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            {"feature_key": "type1_id", "num_embeddings": utils.NUM_TYPES, "embedding_dim": settings.TYPE_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            {"feature_key": "type2_id", "num_embeddings": utils.NUM_TYPES, "embedding_dim": settings.TYPE_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            {"feature_key": "status_id", "num_embeddings": utils.NUM_STATUSES, "embedding_dim": settings.STATUS_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            # Assuming GENDER_EMBED_DIM is defined, e.g., GENDER_EMBED_DIM = 8
            {"feature_key": "gender_id", "num_embeddings": len(settings.GENDERS) + 1, "embedding_dim": settings.GENDER_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
        ]
        for i in range(1, 5): # 4 moves
            pokemon_categorical_configs.append(
                {"feature_key": f"move{i}_id", "num_embeddings": utils.NUM_MOVES, "embedding_dim": settings.MOVE_EMBED_DIM, "padding_idx": settings.PADDING_IDX}
            )
        d_model_pokemon_categorical = sum(cfg['embedding_dim'] for cfg in pokemon_categorical_configs)

        # Create a single, shared CategoricalProcessor for all Pokemon-related entities.
        # This is crucial for efficiency, as it prevents duplicating massive embedding tables.
        shared_pokemon_cat_processor = CategoricalProcessor(
            d_model=d_model_pokemon_categorical,
            feature_configs=pokemon_categorical_configs
        )

        self.active_pokemon_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, # This is the *final* d_model for this processor's output token
            entity_name="PlayerActivePokemon",
            # Pass the shared processor instead of the raw config.
            categorical_processor=shared_pokemon_cat_processor,
            d_model_categorical=d_model_pokemon_categorical, # Output dim of CategoricalProcessor
            numerical_keys=settings.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM # Output dim of NumericalProcessor
        )
        self.opponent_active_pokemon_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, 
            entity_name="OpponentActivePokemon",
            categorical_processor=shared_pokemon_cat_processor,
            d_model_categorical=d_model_pokemon_categorical,
            numerical_keys=settings.ACTIVE_POKEMON_NUMERICAL_FEATURE_KEYS,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM
        )

        # Bench Pokemon
        self.bench_pokemon_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, 
            entity_name="PlayerBenchPokemon",
            categorical_processor=shared_pokemon_cat_processor,
            d_model_categorical=d_model_pokemon_categorical,
            numerical_keys=settings.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM
        )
        self.opponent_bench_pokemon_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, 
            entity_name="OpponentBenchPokemon",
            categorical_processor=shared_pokemon_cat_processor,
            d_model_categorical=d_model_pokemon_categorical,
            numerical_keys=settings.BENCH_POKEMON_NUMERICAL_FEATURE_KEYS,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM
        )
        # Side Conditions

        side_categorical_configs = None
        d_model_side_categorical = None
        self.p1_side_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, # Changed from settings.D_MODEL_SIDE
            entity_name="PlayerSideConditions",
            categorical_configs=side_categorical_configs,
            d_model_categorical=d_model_side_categorical,
            numerical_keys=settings.PLAYER_SIDE_NUMERICAL_KEYS,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM
        )
        self.p2_side_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, # Changed from settings.D_MODEL_SIDE
            entity_name="OpponentSideConditions",
            categorical_configs=side_categorical_configs,
            d_model_categorical=d_model_side_categorical,
            numerical_keys=settings.OPPONENT_SIDE_NUMERICAL_KEYS,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM
        )
        # Field Conditions
        field_weather_numerical_keys = []
        for info in settings.FIELD_AND_WEATHER_PROCESSING_MAP.values():
            if "key_presence" in info:
                field_weather_numerical_keys.append(info["key_presence"])
            if info.get("source_enum_type") == "Field" and "key_duration" in info:
                field_weather_numerical_keys.append(info["key_duration"])
        
        field_weather_numerical_keys.append("current_weather_duration_normalized") # Add your key for overall weather duration
        field_weather_numerical_keys = list(dict.fromkeys(field_weather_numerical_keys)) # Remove duplicates
        
        field_weather_categorical_configs = [
            {"feature_key": "active_weather_id", "num_embeddings": utils.NUM_FIELDS_AND_WEATHERS, "embedding_dim": settings.FIELD_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
            {"feature_key": "active_terrain_id", "num_embeddings": utils.NUM_FIELDS_AND_WEATHERS, "embedding_dim": settings.FIELD_EMBED_DIM, "padding_idx": settings.PADDING_IDX},
        ]
        d_model_field_weather_categorical = sum(cfg['embedding_dim'] for cfg in field_weather_categorical_configs)
        # Or a fixed intermediate projection dimension

        self.field_weather_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, # Changed from settings.FIELD_EMBED_DIM
            entity_name="FieldAndWeatherState",
            categorical_configs=field_weather_categorical_configs,
            d_model_categorical=d_model_field_weather_categorical,
            numerical_keys=field_weather_numerical_keys,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM # Or specific for field/weather numerical part
        )
        # Request Info (Simplified for now)
        request_categorical_configs = None
        d_model_request_categorical = None

        self.request_processor = ModularFeatureProcessor(
            d_model=settings.D_MODEL, # Or a specific d_model for request context
            entity_name="BattleRequestInfo",
            categorical_configs=request_categorical_configs,
            d_model_categorical=d_model_request_categorical,
            numerical_keys=settings.request_numerical_keys,
            d_model_numerical=settings.NUMERICAL_INTERMEDIATE_DIM # Or another suitable value
        )
        # Padding Token Processor (Generates a learnable padding embedding)
        # self.pad_processor = nn.Embedding(1, d_model) # Single padding token type
        self.pad_processor = PaddingProcessor(d_model)

        # --- Positional Encoding ---
        self.positional_encoding = PositionalEncoding(d_model, max_len=max_seq_len)

        # --- Token Type Definition (Defines the fixed sequence structure) ---
        # This structure MUST match how features are extracted and assigned below
        self.token_structure = self._define_token_structure()

        # --- Mapping from structure name to processor ---
        self.processor_map = {
            'p1_active': self.active_pokemon_processor,
            'p1_bench': self.bench_pokemon_processor,
            'p2_active': self.opponent_active_pokemon_processor,
            'p2_bench': self.opponent_bench_pokemon_processor,
            'p1_side': self.p1_side_processor,
            'p2_side': self.p2_side_processor,
            'field': self.field_weather_processor,
            'request': self.request_processor,
            'pad': self.pad_processor # Special case handled in forward
        }


    def _define_token_structure(self) -> List[Tuple[str, int]]:
        """
        Defines the fixed sequence structure. Each element is a tuple:
        (token_type_name, number_of_tokens_for_this_type).
        The order here dictates the final sequence order.
        """
        structure = [
            ('p1_active', 1),
            ('p1_bench', settings.MAX_TEAM_SIZE - 1), # Bench slots = Total - Active
            ('p2_active', 1),
            ('p2_bench', settings.MAX_TEAM_SIZE - 1),
            ('p1_side', 1), # Single token representing player's side state
            ('p2_side', 1), # Single token representing opponent's side state
            ('field', 1),   # Single token representing field state
            ('request', 1)  # Single token representing request info (can be expanded)
        ]
        # Calculate total length defined by structure
        current_len = sum(count for _, count in structure)

        # Add padding if structure is shorter than max_seq_len
        if current_len < self.max_seq_len:
            structure.append(('pad', self.max_seq_len - current_len))
        elif current_len > self.max_seq_len:
            # This shouldn't happen with careful design, but raise error if it does
            raise ValueError(f"Defined token structure length ({current_len}) exceeds max_seq_len ({self.max_seq_len})")

        return structure


    def forward(self, source: Union[Battle, Dict[str, Any]], device: Optional[torch.device]=None) -> torch.Tensor:
        """
        Process either a Battle object or structured feature dictionary.
        
        Args:
            source: Either a poke-env Battle object or a structured feature dictionary
            device: Device to place tensors on
            
        Returns:
            Processed tensor sequence ready for transformer input
        """
        if device is None:
            device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device('cpu')

        # Use unified feature extraction for both Battle objects and parsed data
        extracted_structured_features = extract_features_unified(source, self.dmg_calc)

        processed_tokens: List[torch.Tensor] = []
        for token_type_name, count in self.token_structure:
            processor_module = self.processor_map[token_type_name]
            raw_features_for_token_type = extracted_structured_features.get(token_type_name)

            if token_type_name == 'pad':
                pad_processor = self.processor_map['pad'] # Explicitly get PaddingProcessor
                for _ in range(count):
                    # PaddingProcessor takes an empty dict and returns [d_model]
                    token_embedding = pad_processor({})
                    processed_tokens.append(token_embedding.unsqueeze(0)) # Make it [1, d_model]

            elif isinstance(raw_features_for_token_type, list): # e.g., p1_bench
                for single_entity_features_dict in raw_features_for_token_type:
                    tensor_entity_features = utils.convert_features_to_tensors(single_entity_features_dict, device)
                    # ModularFeatureProcessor for single entity returns [1, d_model]
                    token_embedding = processor_module(tensor_entity_features)
                    processed_tokens.append(token_embedding) # Already [1, d_model]
            elif isinstance(raw_features_for_token_type, dict): # e.g., p1_active, p1_side, field, request
                tensor_entity_features = utils.convert_features_to_tensors(raw_features_for_token_type, device)
                # ModularFeatureProcessor for single entity returns [1, d_model]
                token_embedding = processor_module(tensor_entity_features)
                processed_tokens.append(token_embedding) # Already [1, d_model]
            else:
                # This case should ideally not be reached
                print(f"Warning: Unexpected feature type or missing features for {token_type_name}. Creating zero padding.")
                for _ in range(count):
                    processed_tokens.append(torch.zeros((1, self.d_model), device=device))


        if not processed_tokens:
             print("Warning: No tokens were processed. Returning zero tensor.")
             return torch.zeros((1, self.max_seq_len, self.d_model), device=device)

        sequence = torch.cat(processed_tokens, dim=0) # Shape [current_actual_seq_len, d_model]
        
        sequence_batched = sequence.unsqueeze(0) # Add batch dimension -> [1, current_actual_seq_len, d_model]

        # Ensure sequence length matches max_seq_len before positional encoding
        if sequence_batched.shape[1] < self.max_seq_len:
            padding_needed = self.max_seq_len - sequence_batched.shape[1]
            padding_tensors = torch.zeros((1, padding_needed, self.d_model), device=device)
            sequence_batched = torch.cat((sequence_batched, padding_tensors), dim=1)
        elif sequence_batched.shape[1] > self.max_seq_len:
            sequence_batched = sequence_batched[:, :self.max_seq_len, :]
        # Now sequence_batched is [1, max_seq_len, d_model]

        final_sequence = self.positional_encoding(sequence_batched)

        # --- Zero out padding tokens AFTER positional encoding to ensure they are identical ---
        num_content_tokens = 0
        for token_type, count in self.token_structure:
            if token_type != 'pad':
                num_content_tokens += count
        
        if num_content_tokens < self.max_seq_len:
            final_sequence[:, num_content_tokens:, :] = 0.0

        return final_sequence.to(device)
