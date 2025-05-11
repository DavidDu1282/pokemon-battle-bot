# pokemon_ai/processors.py
import torch
import torch.nn as nn
import torch.nn.functional as F # For potential aggregation functions
from ... import config
from ... import utils
from ...utils import safe_get
from typing import Dict, Any, List, Optional

# --- Base Processor ---
class BaseProcessor(nn.Module):
    """Abstract base class for processors to ensure consistent interface."""
    def __init__(self, d_model):
        super().__init__()
        self.d_model = d_model
        # Initialize projection and layer_norm as None, will be created lazily
        self.projection = None
        self.layer_norm = None

    def forward(self, features):
        # features: dictionary containing TENSOR features for one token
        raise NotImplementedError

    def _project_and_norm(self, combined_features):
        """Applies the final projection and layer normalization."""
        # combined_features should be a 1D tensor (or batch_size x feature_dim)
        if combined_features.dim() == 0 or combined_features.numel() == 0:
            print(f"Warning: Combined features tensor is empty or scalar in {self.__class__.__name__}. Returning zero tensor.")
            # Ensure returning a tensor of the correct shape and device
            # Assume called within forward, get device from a parameter if possible
            device = next(self.parameters()).device if len(list(self.parameters())) > 0 else torch.device('cpu') # Fallback device
            return torch.zeros(self.d_model, device=device)

        # Infer input dimension lazily on first forward pass
        if self.projection is None:
            device = combined_features.device
            input_dim = combined_features.shape[-1]
            if input_dim == 0:
                print(f"Warning: Deduced input_dim is 0 in {self.__class__.__name__}. Returning zero tensor.")
                return torch.zeros(self.d_model, device=device)
            self.projection = nn.Linear(input_dim, self.d_model).to(device)
            self.layer_norm = nn.LayerNorm(self.d_model).to(device)

        # Check for dimension mismatch (can happen if input features change unexpectedly)
        if combined_features.shape[-1] != self.projection.in_features:
            print(f"Warning: Feature dimension mismatch in {self.__class__.__name__}. Expected {self.projection.in_features}, got {combined_features.shape[-1]}. Reinitializing projection layer.")
            # Reinitialize layers
            device = combined_features.device
            input_dim = combined_features.shape[-1]
            self.projection = nn.Linear(input_dim, self.d_model).to(device)
            self.layer_norm = nn.LayerNorm(self.d_model).to(device)
            # It might be safer to raise an error here depending on the expected stability

        projected = self.projection(combined_features)
        normed = self.layer_norm(projected)
        return normed


class NumericalProcessor(BaseProcessor):
    """
    Processes a tensor of numerical features using internal layers
    before applying the final BaseProcessor projection/normalization.

    Inherits from BaseProcessor and utilizes its _project_and_norm method
    for the final projection to d_model and layer normalization.
    """
    def __init__(self, d_model: int, num_features: int, internal_dim: Optional[int] = None):
        """
        Args:
            d_model: The final output dimension (inherited from BaseProcessor).
            num_features: The number of input numerical features expected.
            internal_dim: The dimension of the intermediate layer. If None,
                          defaults to d_model.
        """
        super().__init__(d_model)
        self.num_features = num_features
        self._internal_dim = internal_dim if internal_dim is not None else d_model

        # Internal processing layers (applied before the final projection)
        self.internal_layer_norm = nn.LayerNorm(self.num_features)
        # Linear layer to process/transform features to internal_dim
        self.internal_linear = nn.Linear(self.num_features, self._internal_dim)
        self.internal_activation = nn.ReLU()

        # The final projection to d_model and LayerNorm is handled by BaseProcessor.

    def forward(self, features: Dict[str, Any]) -> torch.Tensor:
        """
        Processes numerical features extracted from the input dictionary.

        Args:
            features: A dictionary expected to contain the key 'numerical_values'
                      mapped to a tensor of shape (batch_size, num_features) or (num_features,).

        Returns:
            A tensor representing the processed numerical features, projected
            to d_model. Shape: (batch_size, d_model) or (d_model,) if input was 1D.
        """
        if 'numerical_values' not in features:
            print(f"Warning: 'numerical_values' key not found in features for {self.__class__.__name__}. Returning zero tensor.")
            try:
                device = next(self.parameters()).device
            except StopIteration:
                device = torch.device('cpu')
            # Returning shape (d_model,) as batch size is unknown
            return torch.zeros(self.d_model, device=device)

        numerical_input = features['numerical_values']

        # --- Input Validation ---
        if not isinstance(numerical_input, torch.Tensor):
            raise TypeError(f"{self.__class__.__name__} expects 'numerical_values' to be a torch.Tensor, got {type(numerical_input)}")

        # Ensure tensor is on the same device as the module's internal layers
        # This assumes the module has been moved to the correct device beforehand (e.g., model.to(device))
        expected_device = self.internal_linear.weight.device
        if numerical_input.device != expected_device:
            # print(f"Warning: Moving input tensor to device {expected_device} in {self.__class__.__name__}")
            numerical_input = numerical_input.to(expected_device)

        original_dim = numerical_input.dim()
        if original_dim == 1:
            numerical_input = numerical_input.unsqueeze(0)
        elif original_dim == 0:
            raise ValueError(f"{self.__class__.__name__} received a scalar input, expects at least 1D tensor.")
        elif original_dim > 2:
            raise ValueError(f"{self.__class__.__name__} received input with {original_dim} dimensions, expects 1D or 2D tensor.")

        if numerical_input.shape[-1] != self.num_features:
            raise ValueError(f"{self.__class__.__name__} expected {self.num_features} features, but got tensor with shape {numerical_input.shape}")

        # --- Internal Processing Steps ---
        x = self.internal_layer_norm(numerical_input)
        x = self.internal_linear(x)

        # 3. Apply the activation function
        intermediate_output = self.internal_activation(x)
        # intermediate_output shape: (batch_size, _internal_dim)

        # --- Final Projection and Normalization ---
        final_output = self._project_and_norm(intermediate_output)
        # final_output shape: (batch_size, d_model)

        # --- Adjust Output Shape ---
        if original_dim == 1 and final_output.dim() == 2 and final_output.shape[0] == 1:
            final_output = final_output.squeeze(0)
            # final_output shape: (d_model,)

        return final_output

# --- Token Processors ---

class PokemonProcessor(BaseProcessor):
    def __init__(self, d_model: int, is_active_processor: bool = False, numerical_internal_dim: int = 128):
        """
        Processes features for a single Pokémon.

        Args:
            d_model: The final output dimension for the processor.
            is_active_processor: If True, includes processing for active Pokémon features (moves, etc.).
            numerical_internal_dim: The hidden dimension size within the internal MLP
                                      of the NumericalProcessor.
        """
        super().__init__(d_model)
        self.is_active_processor = is_active_processor

        # --- Embeddings ---
        self.species_embed = nn.Embedding(utils.NUM_POKEMON_FORMS, config.POKEMON_EMBED_DIM, padding_idx=config.PADDING_IDX)
        self.item_embed = nn.Embedding(utils.NUM_ITEMS, config.ITEM_EMBED_DIM, padding_idx=config.PADDING_IDX)
        self.ability_embed = nn.Embedding(utils.NUM_ABILITIES, config.ABILITY_EMBED_DIM, padding_idx=config.PADDING_IDX)
        self.type1_embed = nn.Embedding(utils.NUM_TYPES, config.TYPE_EMBED_DIM, padding_idx=config.PADDING_IDX)
        self.type2_embed = nn.Embedding(utils.NUM_TYPES, config.TYPE_EMBED_DIM, padding_idx=config.PADDING_IDX)
        self.status_embed = nn.Embedding(utils.NUM_STATUS, config.STATUS_EMBED_DIM, padding_idx=config.PADDING_IDX)

        # Active-specific features
        self.move_embeds = None
        if self.is_active_processor:
            # More concise way to handle move embeddings if they are the same dimension
            self.move_embeds = nn.ModuleList([
                nn.Embedding(utils.NUM_MOVES, config.MOVE_EMBED_DIM, padding_idx=config.PADDING_IDX) for _ in range(4)
            ])

        # --- Calculate Expected Numerical Feature Keys and Input Dim ---
        self.numerical_feature_keys: List[str] = []
        num_numerical_features = 0

        # Base features
        self.numerical_feature_keys.extend(['hp_fraction', 'stats', 'boosts'])
        num_numerical_features += 1 + 6 + 6 # hp_frac(1), stats(6), boosts(6)

        if self.is_active_processor:
            # Active features
            self.numerical_feature_keys.append('pp_fractions')
            num_numerical_features += 4 # pp_fractions(4)
            # Add keys for other active numerical flags: e.g., 'can_dynamax', 'is_tera'
            # self.numerical_feature_keys.extend(['can_dynamax', 'is_tera'])
            # num_numerical_features += 1 + 1

        # --- Numerical Processor Instance ---
        self.numerical_processor: Optional[NumericalProcessor] = None
        if num_numerical_features > 0:
            self.numerical_processor = NumericalProcessor(
                input_dim=num_numerical_features,
                internal_dim=numerical_internal_dim,
                d_model=config.NUMERICAL_INTERMEDIATE_DIM # Output dim for this step
            )

        # --- Final Projection Layer (defined in BaseProcessor) ---
        # Calculate the total dimension before final projection
        total_embed_dim = config.POKEMON_EMBED_DIM + config.ITEM_EMBED_DIM + config.ABILITY_EMBED_DIM + \
                          config.TYPE_EMBED_DIM + config.TYPE_EMBED_DIM + config.STATUS_EMBED_DIM
        if self.is_active_processor:
            total_embed_dim += 4 * config.MOVE_EMBED_DIM

        total_pre_projection_dim = total_embed_dim
        if self.numerical_processor:
            total_pre_projection_dim += config.NUMERICAL_INTERMEDIATE_DIM

        # Initialize the projection layer inherited from BaseProcessor
        self._initialize_projection(total_pre_projection_dim)

    def _get_expected_device(self) -> torch.device:
        """Gets the device the model parameters are on."""
        return next(self.parameters()).device

    def forward(self, features: Dict[str, Any]) -> torch.Tensor:
        """
        Processes the input feature dictionary for a Pokémon.

        Args:
            features: Dictionary of TENSORS for this pokemon token. Assumes tensors
                      are already on the correct device and appropriately shaped (e.g., scalar for IDs).
                      Keys depend on is_active_processor and defined numerical features.

        Returns:
            A tensor of shape (d_model,) representing the processed Pokémon features.
        """
        if not features:
            print("Warning: Received empty features dictionary in PokemonProcessor.")
            # Return a zero tensor matching the expected output shape and device
            return torch.zeros(self.d_model, device=self._get_expected_device())

        # Determine device from an input tensor if possible, otherwise from parameters
        # Assumes at least one feature is a tensor if dict is not empty.
        device = self._get_expected_device() # Default to model's device
        for val in features.values():
            if isinstance(val, torch.Tensor):
                device = val.device
                break

        # Provide default index (PADDING_IDX) if key is missing
        default_idx_tensor = torch.tensor(config.PADDING_IDX, dtype=torch.long, device=device) # Use scalar tensor

        # --- Embedding Lookups ---
        species_id = safe_get(features, 'species_id', default_idx_tensor)
        item_id = safe_get(features, 'item_id', default_idx_tensor)
        ability_id = safe_get(features, 'ability_id', default_idx_tensor)
        type1_id = safe_get(features, 'type1_id', default_idx_tensor)
        type2_id = safe_get(features, 'type2_id', default_idx_tensor)
        status_id = safe_get(features, 'status_id', default_idx_tensor)

        # Perform embedding lookups (output shape depends on input id shape, usually scalar -> embed_dim)
        species_emb = self.species_embed(species_id.to(device))
        item_emb = self.item_embed(item_id.to(device))
        ability_emb = self.ability_embed(ability_id.to(device))
        type1_emb = self.type1_embed(type1_id.to(device))
        type2_emb = self.type2_embed(type2_id.to(device))
        status_emb = self.status_embed(status_id.to(device))

        embedding_parts: List[torch.Tensor] = [species_emb, item_emb, ability_emb, type1_emb, type2_emb, status_emb]

        # Active-specific embeddings
        if self.is_active_processor and self.move_embeds is not None:
            move_embs = []
            for i in range(4):
                move_id = safe_get(features, f'move{i+1}_id', default_idx_tensor)
                move_embs.append(self.move_embeds[i](move_id.to(device)))
                # If using separate layers:
                # move1_id = safe_get(features, 'move1_id', default_idx_tensor)
                # move1_emb = self.move1_embed(move1_id.to(device))
            embedding_parts.extend(move_embs)

        # --- Numerical Features ---
        numerical_vector: Optional[torch.Tensor] = None
        processed_numerical: Optional[torch.Tensor] = None

        if self.numerical_processor is not None and self.numerical_feature_keys:
            numerical_input_parts = []
            # Define default tensors ONCE on the correct device
            default_float_scalar = torch.tensor(0.0, dtype=torch.float32, device=device)
            default_stats_tensor = torch.zeros(6, dtype=torch.float32, device=device)
            default_boosts_tensor = torch.zeros(6, dtype=torch.float32, device=device)
            default_pp_tensor = torch.zeros(4, dtype=torch.float32, device=device)
            # Add defaults for other numerical features if needed

            # Retrieve and ensure correct type/shape
            hp_fraction = safe_get(features, 'hp_fraction', default_float_scalar).float().flatten() # Ensure scalar -> 1D
            stats = safe_get(features, 'stats', default_stats_tensor).float().flatten() # Ensure (6,) -> (6,)
            boosts = safe_get(features, 'boosts', default_boosts_tensor).float().flatten() # Ensure (6,) -> (6,)

            numerical_input_parts.extend([hp_fraction, stats, boosts])

            if self.is_active_processor:
                pp_fractions = safe_get(features, 'pp_fractions', default_pp_tensor).float().flatten() # Ensure (4,) -> (4,)
                numerical_input_parts.append(pp_fractions)
                # Add retrieval for other active numerical features:
                # can_dynamax = safe_get(features, 'can_dynamax', default_float_scalar).float().flatten()
                # is_tera = safe_get(features, 'is_tera', default_float_scalar).float().flatten()
                # numerical_input_parts.extend([can_dynamax, is_tera])

            # Concatenate all numerical features into a single vector
            try:
                numerical_vector = torch.cat(numerical_input_parts)
                # Call the numerical processor
                processed_numerical = self.numerical_processor(numerical_vector)
            except RuntimeError as e:
                print(f"Error concatenating or processing numerical features: {e}")
                print(f"Feature dict keys: {list(features.keys())}")
                # Debug: Print shapes of parts that should be concatenated
                for i, part in enumerate(numerical_input_parts):
                    print(f"  Num part {i}: shape={part.shape}, dtype={part.dtype}, device={part.device}")
                # Fallback: create a zero tensor of the expected output shape
                processed_numerical = torch.zeros(config.NUMERICAL_INTERMEDIATE_DIM, device=device)


        # --- Combine Features ---
        # Flatten embeddings just before concatenation if they aren't already 1D
        # (This depends on whether input IDs were scalars or batches)
        # Assuming input IDs are scalars, embeddings should be (embed_dim,)
        # If input IDs are (B,), embeddings are (B, embed_dim). Adjust logic for batch processing.
        all_feature_parts: List[torch.Tensor] = [emb.flatten() for emb in embedding_parts]

        if processed_numerical is not None:
            all_feature_parts.append(processed_numerical.flatten()) # Ensure it's 1D

        # Concatenate all parts
        try:
            combined = torch.cat(all_feature_parts)
        except RuntimeError as e:
            print(f"Error concatenating final features: {e}")
            # Debug: Print shapes of all parts
            for i, part in enumerate(all_feature_parts):
                print(f"  Final part {i}: shape={part.shape}, dtype={part.dtype}, device={part.device}")
            # Fallback: return a zero tensor of the final dimension
            return torch.zeros(self.d_model, device=device)

        # --- Project and Normalize ---
        output_embedding = self._project_and_norm(combined) # Inherited method

        return output_embedding


class SideProcessor(nn.Module):
    """
    Processes side condition features for one side of the battle (player or opponent).

    Gathers numerical features representing side conditions (hazards, screens, etc.)
    and uses a NumericalProcessor to transform them into a d_model embedding.
    Note: This processor itself doesn't inherit from BaseProcessor directly,
          but it uses a NumericalProcessor which does.
    """
    def __init__(self, d_model: int):
        """
        Args:
            d_model: The final output dimension.
        """
        super().__init__()
        self.d_model = d_model
        # Get expected number and keys from utils (or mocks)
        self.num_side_conditions = utils.NUM_SIDE_CONDITIONS
        self.side_condition_keys = config.SIDE_CONDITION_KEYS

        if self.num_side_conditions <= 0:
            raise ValueError("num_side_conditions must be positive. Check utils/config definition.")

        # Instantiate the NumericalProcessor to handle the collected side condition values
        # The internal dimension can be configured, e.g., via NUMERICAL_INTERMEDIATE_DIM
        self.numerical_processor = NumericalProcessor(
            d_model=d_model,
            num_features=self.num_side_conditions,
            internal_dim=config.NUMERICAL_INTERMEDIATE_DIM # Use configured value
        )

    def forward(self, features: Dict[str, Any]) -> torch.Tensor:
        """
        Extracts side condition numerical values, processes them using
        NumericalProcessor, and returns the final d_model embedding.

        Args:
            features: A dictionary containing raw side condition data for *one side*.
                      Expected keys correspond to `self.side_condition_keys`.
                      Values should be numerical (e.g., 0/1 for presence,
                      counts for layers normalized, turn timers normalized 0-1).
                      Handles missing keys by defaulting to 0.0.

        Returns:
            A tensor of shape (d_model,) representing the processed side features.
        """
        side_values = []

        # Determine target device: Check parameters first, then input tensors, fallback CPU
        try:
            # Prefer device of the internal numerical processor's parameters
            device = next(self.numerical_processor.parameters()).device
        except StopIteration:
            # If no parameters yet (e.g., layers not initialized), check input
            example_tensor = next((v for v in features.values() if isinstance(v, torch.Tensor)), None)
            device = example_tensor.device if example_tensor is not None else torch.device('cpu')

        for key in self.side_condition_keys:
            # Use safe_get to handle missing keys, default to 0.0
            # Ensure values are floats for consistency before adding to list
            value = float(safe_get(features, key, 0.0))
            side_values.append(value)

        # Convert the list of numerical values into a tensor
        # Ensure the tensor is created on the correct device
        numerical_input_tensor = torch.tensor(side_values, dtype=torch.float32, device=device)

        # --- Input Validation/Adjustment for NumericalProcessor ---
        # Ensure the tensor has the exact expected number of features.
        # This guards against mismatches between SIDE_CONDITION_KEYS and num_side_conditions
        # or changes in the input `features` dictionary structure.
        current_len = numerical_input_tensor.shape[0]
        if current_len != self.num_side_conditions:
            # print(f"Warning: Mismatch in SideProcessor feature count. Expected {self.num_side_conditions}, got {current_len} for keys: {self.side_condition_keys}. Adjusting tensor.")
            if current_len < self.num_side_conditions:
                # Pad with zeros if too short
                padding_size = self.num_side_conditions - current_len
                padding = torch.zeros(padding_size, dtype=torch.float32, device=device)
                numerical_input_tensor = torch.cat((numerical_input_tensor, padding), dim=0)
            else:
                # Truncate if too long
                numerical_input_tensor = numerical_input_tensor[:self.num_side_conditions]


        # Prepare the input dictionary for the NumericalProcessor
        # The key must match what NumericalProcessor expects (i.e., 'numerical_values')
        numerical_features_dict = {'numerical_values': numerical_input_tensor}

        # Delegate processing to the NumericalProcessor instance
        # This handles internal layers and the final projection/norm to d_model
        processed_embedding = self.numerical_processor(numerical_features_dict)

        # Ensure the output is consistently shape (d_model,)
        # NumericalProcessor might return (1, d_model) if input was implicitly batched
        if processed_embedding.dim() > 1:
            processed_embedding = processed_embedding.squeeze(0)
        elif processed_embedding.dim() == 0: # Handle potential scalar output if d_model=1 (unlikely)
            processed_embedding = processed_embedding.unsqueeze(0)

        if processed_embedding.shape[0] != self.d_model:
            # This should ideally not happen if NumericalProcessor works correctly
            print(f"Warning: SideProcessor final embedding shape mismatch. Expected ({self.d_model},), got {processed_embedding.shape}. Check NumericalProcessor.")
            # Attempt to reshape or return zeros, though this indicates a deeper issue
            if processed_embedding.numel() == self.d_model:
                processed_embedding = processed_embedding.view(self.d_model)
            else:
                processed_embedding = torch.zeros(self.d_model, device=processed_embedding.device)

        return processed_embedding

class FieldProcessor(BaseProcessor): 
    def init(self, d_model): 
        super().init(d_model) 
        # Embeddings for field conditions (weather, side_condition, trick room etc.) 
        self.weather_embed = nn.Embedding(utils.NUM_FIELDS_AND_WEATHERS, config.FIELD_EMBED_DIM, padding_idx=config.PADDING_IDX) 
        self.side_condition_embed = nn.Embedding(utils.NUM_SIDE_CONDITIONS, config.FIELD_EMBED_DIM, padding_idx=config.PADDING_IDX) 
        # Could add embeddings for pseudo-weather like Gravity, Trick Room

        # Numerical features: Turns remaining for weather/side_condition/etc.
        num_numerical_features = 3 # Weather turns, side_condition turns, Trick Room turns
        self.numerical_processor = nn.Sequential(
            nn.Linear(num_numerical_features, 32),
            nn.ReLU(),
            nn.LayerNorm(32)
        )

    def forward(self, features):
        device = next(iter(features.values())).device if features else next(self.parameters()).device
        default_idx_tensor = torch.tensor([config.PADDING_IDX], dtype=torch.long, device=device)
        default_scalar_tensor = torch.tensor([0.0], dtype=torch.float, device=device)

        # --- Embedding Lookups ---
        weather_id = safe_get(features, 'weather_id', default_idx_tensor)
        side_condition_id = safe_get(features, 'side_condition_id', default_idx_tensor)
        # Add other field effect IDs (Trick Room could be binary or ID + turns)

        weather_emb = self.weather_embed(weather_id.to(device)).squeeze(0)
        side_condition_emb = self.side_condition_embed(side_condition_id.to(device)).squeeze(0)
        # Get other embeddings...

        embedding_parts = [weather_emb, side_condition_emb] # Add others

        # --- Numerical Features ---
        weather_turns = safe_get(features, 'weather_turns_left', default_scalar_tensor).float() / 8.0 # Normalize?
        side_condition_turns = safe_get(features, 'side_condition_turns_left', default_scalar_tensor).float() / 5.0 # Normalize?
        trick_room_turns = safe_get(features, 'trick_room_turns_left', default_scalar_tensor).float() / 5.0 # Normalize?

        numerical_parts = [weather_turns, side_condition_turns, trick_room_turns]

        # Concatenate numerical features
        numerical_vector = torch.cat([p.flatten() for p in numerical_parts if isinstance(p, torch.Tensor) and p.numel() > 0])

        # Pad/truncate if needed (similar to SideProcessor)
        if numerical_vector.shape[0] != self.numerical_processor[0].in_features:
            print(f"Warning: Numerical feature dimension mismatch in FieldProcessor. Expected {self.numerical_processor[0].in_features}, got {numerical_vector.shape[0]}. Padding/Truncating.")
            target_dim = self.numerical_processor[0].in_features
            current_dim = numerical_vector.shape[0]
            if current_dim < target_dim:
                padding = torch.zeros(target_dim - current_dim, device=device)
                numerical_vector = torch.cat((numerical_vector, padding))
            elif current_dim > target_dim:
                numerical_vector = numerical_vector[:target_dim]

        processed_numerical = self.numerical_processor(numerical_vector)

        # --- Combine Features ---
        all_feature_parts = embedding_parts + [processed_numerical]
        combined = torch.cat(all_feature_parts)

        # --- Project and Normalize ---
        output_embedding = self._project_and_norm(combined)
        return output_embedding

class RequestProcessor(BaseProcessor): 
    """ Processes the 'request' part of the state, 
    which indicates what decisions are available (switch, move, tera, etc.). 
    This processor might be simpler, potentially just encoding flags or available action IDs. """ 
    def init(self, d_model): 
        super().init(d_model) 
        # Example: Embeddings for types of requests or available major actions 
        self.request_type_embed = nn.Embedding(10, 32, padding_idx=config.PADDING_IDX) 
        # e.g., MoveRequest, SwitchRequest, WaitRequest
            # Numerical flags for available actions
        num_numerical_features = 1 + 1 + 1 + 6 # CanMove, CanSwitch, CanTera, CanSwitch[6] flags
        # Consider adding flags for CanMega, CanZMove, CanDynamax if supporting other gens
        self.numerical_processor = nn.Sequential(
            nn.Linear(num_numerical_features, 64),
            nn.ReLU(),
            nn.LayerNorm(64)
        )

    def forward(self, features):
        device = next(iter(features.values())).device if features else next(self.parameters()).device
        default_scalar_tensor = torch.tensor([0.0], dtype=torch.float, device=device)
        default_idx_tensor = torch.tensor([config.PADDING_IDX], dtype=torch.long, device=device)

        embedding_parts = []
        # Example: Embed the overall request type if available
        request_type_id = safe_get(features, 'request_type_id', default_idx_tensor)
        request_type_emb = self.request_type_embed(request_type_id.to(device)).squeeze(0)
        embedding_parts.append(request_type_emb)

        # --- Numerical Features (Flags) ---
        can_move = safe_get(features, 'can_move', default_scalar_tensor).float()
        can_switch = safe_get(features, 'can_switch', default_scalar_tensor).float()
        can_tera = safe_get(features, 'can_tera', default_scalar_tensor).float()
        # Individual switch availability flags (if detailed request info is parsed)
        can_switch_pkmn = safe_get(features, 'can_switch_pokemon_flags', torch.zeros(6, device=device)).float() # Size 6 for team size

        numerical_parts = [
            can_move.flatten(),
            can_switch.flatten(),
            can_tera.flatten(),
            can_switch_pkmn.flatten()
        ]

        # Concatenate numerical features
        numerical_vector = torch.cat([p for p in numerical_parts if p.numel() > 0])

        # Pad/truncate if needed
        if numerical_vector.shape[0] != self.numerical_processor[0].in_features:
            print(f"Warning: Numerical feature dimension mismatch in RequestProcessor. Expected {self.numerical_processor[0].in_features}, got {numerical_vector.shape[0]}. Padding/Truncating.")
            target_dim = self.numerical_processor[0].in_features
            current_dim = numerical_vector.shape[0]
            if current_dim < target_dim:
                padding = torch.zeros(target_dim - current_dim, device=device)
                numerical_vector = torch.cat((numerical_vector, padding))
            elif current_dim > target_dim:
                numerical_vector = numerical_vector[:target_dim]

        processed_numerical = self.numerical_processor(numerical_vector)

        # --- Combine Features ---
        all_feature_parts = embedding_parts + [processed_numerical]
        combined = torch.cat(all_feature_parts)

        # --- Project and Normalize ---
        output_embedding = self._project_and_norm(combined)
        return output_embedding

class PaddingProcessor(BaseProcessor): 
    """A dummy processor that always returns a zero vector for PAD tokens.""" 
    def init(self, d_model): 
        super().init(d_model) 
        # No learnable parameters needed
    def forward(self, features):
        # features will likely be an empty dict or None for PAD
        # We need the device context if possible
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu') # Default device
        # Try to get device from parameters if any exist (shouldn't for this processor)
        try:
            device = next(self.parameters()).device
        except StopIteration:
            pass # No parameters, use default

        return torch.zeros(self.d_model, device=device)