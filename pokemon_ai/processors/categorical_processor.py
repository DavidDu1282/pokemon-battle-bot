# pokemon_ai/processors/categorical_processor.py
import torch
import torch.nn as nn
from typing import List, Dict, TypedDict, Optional

# Assuming BaseProcessor exists in the same directory or is importable
from .base_processor import BaseProcessor

# Define a structure for configuring each categorical feature
class CategoricalFeatureConfig(TypedDict):
    feature_key: str        # Key in the input features dictionary (e.g., "species_id", "item_id")
    num_embeddings: int     # Vocabulary size (e.g., config.NUM_SPECIES)
    embedding_dim: int      # Dimension for this specific embedding (e.g., config.SPECIES_EMBED_DIM)
    padding_idx: Optional[int] # Padding index for the embedding table (e.g., config.PADDING_IDX)

class CategoricalProcessor(BaseProcessor):
    """
    Processes multiple categorical features using individual embedding layers
    and concatenates their outputs.

    Retrieves specified categorical features (integer IDs) from the input
    dictionary, looks up their embeddings using dedicated nn.Embedding layers,
    concatenates the resulting embedding vectors, and then uses the base
    class's projection and normalization.
    """
    def __init__(self, d_model: int, feature_configs: List[CategoricalFeatureConfig]):
        """
        Initializes the CategoricalProcessor.

        Args:
            d_model: The target dimension for the final output embedding,
                     passed to the BaseProcessor for the final projection.
            feature_configs: A list of dictionaries, where each dictionary
                             configures one categorical feature to be processed.
                             See CategoricalFeatureConfig TypedDict for structure.

        Raises:
            ValueError: If feature_configs is empty or invalid.
        """
        super().__init__(d_model) # d_model is for the final projection output

        if not isinstance(feature_configs, list) or not feature_configs:
            raise ValueError("feature_configs must be a non-empty list of configuration dictionaries.")

        self.feature_configs = feature_configs
        self.embeddings = nn.ModuleDict()
        total_embedding_dim = 0

        # Create embedding layer for each configured feature
        for config in self.feature_configs:
            key = config['feature_key']
            num_embeddings = config['num_embeddings']
            embedding_dim = config['embedding_dim']
            padding_idx = config.get('padding_idx') # Use .get() as it's Optional

            if key in self.embeddings:
                 raise ValueError(f"Duplicate feature_key '{key}' found in feature_configs.")

            self.embeddings[key] = nn.Embedding(
                num_embeddings=num_embeddings,
                embedding_dim=embedding_dim,
                padding_idx=padding_idx
            )
            total_embedding_dim += embedding_dim

        if total_embedding_dim <= 0:
             raise ValueError("Total embedding dimension calculated from feature_configs must be positive.")

        # Initialize the final projection layer inherited from BaseProcessor
        # This layer will project the concatenated embeddings to d_model
        self._initialize_projection(total_embedding_dim)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Looks up embeddings for specified categorical features, concatenates
        them, and processes the result.

        Args:
            features: A dictionary containing tensor features. Must include
                      entries for all keys specified during initialization
                      in `self.feature_configs`. The tensors associated with
                      these keys should be integer IDs (torch.long).

        Returns:
            A tensor of shape (batch_size, d_model) or (d_model,) after
            embedding lookup, concatenation, projection, and normalization.

        Raises:
            KeyError: If a required feature_key is not found in the features dict.
            TypeError: If a feature is not a torch.Tensor or not of integer type.
        """
        embedding_outputs = []
        batch_shape = None

        # Ensure consistent device usage
        inferred_device = self._get_expected_device() if len(list(self.parameters())) > 0 else \
                          (next(iter(features.values())).device if features else torch.device('cpu'))

        for config_item in self.feature_configs:
            key = config_item['feature_key']

            # # ---- START DETAILED DEBUG for move<N>_id ----
            # if key.startswith("move") and "_id" in key: # Focus on move_N_id keys
            #     print(f"DEBUG CategoricalProcessor: Checking for key '{key}'. Features dict keys: {list(features.keys())}")
            #     if key not in features:
            #         print(f"DEBUG CategoricalProcessor: Key '{key}' is MISSING from input features dict just before lookup.")
            #     elif features[key] is None: # Should be an int tensor after utils.convert_features_to_tensors
            #         print(f"DEBUG CategoricalProcessor: Key '{key}' is PRESENT but its value is None (or raw None before tensor conversion).")
            #     elif isinstance(features[key], torch.Tensor):
            #         print(f"DEBUG CategoricalProcessor: Key '{key}' is PRESENT. Value: {features[key]}, Dtype: {features[key].dtype}")
            #     else:
            #         print(f"DEBUG CategoricalProcessor: Key '{key}' is PRESENT but is not a Tensor. Value: {features[key]}, Type: {type(features[key])}")
            # # ---- END DETAILED DEBUG for move<N>_id ----

            if key not in features:
                # Use padding index for missing features
                padding_idx = self.embeddings[key].padding_idx
                if padding_idx is None:
                    raise KeyError(f"Required feature key '{key}' not found for {self.__class__.__name__} and embedding has no padding_idx.")
                print(f"Warning: Key '{key}' not found in features for {self.__class__.__name__}. Using padding index {padding_idx}.")
                
                # Create appropriate default tensor with batch dimension
                example_tensor = next(iter(features.values())) if features else None
                if example_tensor is not None and example_tensor.dim() > 0:
                    # Match batch dim of other features
                    default_shape = example_tensor.shape[:-1]  # Get batch shape
                    input_ids = torch.full(default_shape, padding_idx, dtype=torch.long, device=inferred_device)
                else:
                    # Fallback to single batch
                    input_ids = torch.tensor([[padding_idx]], dtype=torch.long, device=inferred_device)
            else:
                input_ids = features[key]

            if not isinstance(input_ids, torch.Tensor):
                raise TypeError(f"Feature '{key}' must be a torch.Tensor, got {type(input_ids)} in {self.__class__.__name__}.")

            # Ensure integer type for embedding lookup
            if not input_ids.dtype in [torch.int, torch.long, torch.int8, torch.int16, torch.int32, torch.int64]:
                raise TypeError(f"Feature '{key}' must be an integer tensor for embedding lookup, got {input_ids.dtype} in {self.__class__.__name__}.")

            # Ensure correct device
            input_ids = input_ids.to(inferred_device)

            # Handle different input shapes and ensure consistent batch dimension
            if input_ids.ndim == 0:  # scalar
                input_ids = input_ids.unsqueeze(0).unsqueeze(0)  # make it (1, 1)
            elif input_ids.ndim == 1:  # (value,) or (batch,)
                if input_ids.shape[0] == 1:  # (value,)
                    input_ids = input_ids.unsqueeze(0)  # make it (1, value)
                else:  # (batch,)
                    input_ids = input_ids.unsqueeze(-1)  # make it (batch, 1)

            # Perform embedding lookup
            try:
                embedded_feature = self.embeddings[key](input_ids.long())  # Ensure long type
            except IndexError as e:
                raise IndexError(f"Error looking up embedding for key '{key}' in {self.__class__.__name__}. "
                                f"Input IDs might be out of bounds (vocab size: {self.embeddings[key].num_embeddings}). "
                                f"Input tensor: {input_ids}. Error: {e}") from e

            # Track batch shape for consistency
            current_batch_shape = embedded_feature.shape[:-1]  # Shape before embedding dim
            if batch_shape is None:
                batch_shape = current_batch_shape
            elif batch_shape != current_batch_shape:
                raise ValueError(
                    f"Inconsistent batch shapes found in {self.__class__.__name__} after embedding lookup. "
                    f"Expected shape prefix {batch_shape} but got {current_batch_shape} "
                    f"for key '{key}' (embedding shape: {embedded_feature.shape})."
                )

            embedding_outputs.append(embedded_feature)

        if not embedding_outputs:
            raise ValueError("No embeddings were generated, feature_configs might be effectively empty.")

        # Concatenate along the feature dimension (last dimension)
        try:
            combined_embeddings = torch.cat(embedding_outputs, dim=-1)
        except RuntimeError as e:
            shapes = [t.shape for t in embedding_outputs]
            keys = [cfg['feature_key'] for cfg in self.feature_configs]
            raise ValueError(
                f"Failed to concatenate embedding tensors for keys {keys} "
                f"with shapes {shapes} in {self.__class__.__name__}. Error: {e}"
            ) from e

        # Project and normalize using the base class method
        output = self._project_and_norm(combined_embeddings)
        return output

    def _get_expected_device(self) -> torch.device:
        """Gets the device the model parameters are on."""
        # Small helper to get device, assumes at least one parameter exists
        if len(list(self.parameters())) > 0:
            return next(self.parameters()).device
        else:
            # Fallback if called before model is fully placed on device (e.g. during init)
            # This might not be robust in all scenarios (like model loading)
            # A better approach might involve passing device explicitly or ensuring model is moved first.
            return torch.device('cpu')