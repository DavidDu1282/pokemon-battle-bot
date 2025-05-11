# pokemon_ai/processors/numerical_processor.py
import torch
import torch.nn as nn
from typing import List, Dict

from .base_processor import BaseProcessor

# Used to represent things like hp%, stat stage changes, layers of hazards, turns of weathers,
# and everything else that has information to be represented by numbers
# Reused by other classes, each with an unique set of numeric features needing to be represented
class NumericalProcessor(BaseProcessor):
    """
    Processes a list of numerical features by concatenating them and then
    projecting to the target d_model dimension.
    """
    def __init__(self, d_model: int, feature_keys: List[str]):
        """
        Initializes the NumericalProcessor.

        Args:
            d_model: The target dimension for the final output embedding.
            feature_keys: A list of keys for numerical features to be extracted
                          from the input features dictionary.

        Raises:
            ValueError: If feature_keys is empty or d_model is not positive.
        """
        super().__init__(d_model) # d_model is for the final projection output

        if not isinstance(feature_keys, list) or not feature_keys:
            raise ValueError("feature_keys must be a non-empty list of strings.")
        
        for key in feature_keys:
            if not isinstance(key, str):
                raise ValueError("All feature_keys must be strings.")

        self.feature_keys = feature_keys
        
        # Calculate total input dimension by summing the dimensions of each feature
        # For vector features like stats_normalized (6 values), boosts_normalized (7 values), etc.
        input_dim_for_projection = 0
        for key in feature_keys:
            if key in ['stats_normalized', 'boosts_normalized']:
                input_dim_for_projection += 6  # 6 stats
            elif key == 'pp_fractions':
                input_dim_for_projection += 4  # 4 moves
            elif key in ['status_effects', 'volatile_effects']:
                input_dim_for_projection += 1  # binary flag
            else:
                input_dim_for_projection += 1  # single value features

        if input_dim_for_projection <= 0:
            raise ValueError("Number of feature_keys results in an input dimension of 0 or less.")

        # Initialize the projection layer inherited from BaseProcessor
        self._initialize_projection(input_dim_for_projection)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Extracts specified numerical features, concatenates them, and then
        projects and normalizes the result.

        Args:
            features: A dictionary containing tensor features. Must include
                      entries for all keys specified in `self.feature_keys`.
                      Tensors associated with these keys should be numerical
                      (e.g., float, or can be cast to float) and typically
                      1D (value) or 2D (batch, value) or (batch, vector_dim).
                      The processor will flatten them appropriately if they are vectors.

        Returns:
            A tensor of shape (batch_size, d_model) or (d_model,) after
            concatenation, projection, and normalization.
        """
        numerical_values = []
        expected_device = self._get_expected_device()
        batch_shape = None

        for key in self.feature_keys:
            if key not in features:
                raise KeyError(f"Required numerical feature key '{key}' not found in input features dict for {self.__class__.__name__}.")
            
            value_tensor = features[key]
            if not isinstance(value_tensor, torch.Tensor):
                raise TypeError(f"Feature '{key}' must be a torch.Tensor, got {type(value_tensor)}.")

            # Ensure tensor is on the correct device and is float
            value_tensor = value_tensor.to(device=expected_device, dtype=torch.float32)

            # Handle different input shapes and ensure consistent batch dimension
            if value_tensor.ndim == 0:  # scalar
                value_tensor = value_tensor.unsqueeze(0).unsqueeze(0)  # make it (1, 1)
            elif value_tensor.ndim == 1:  # (value,) or (batch,)
                if value_tensor.shape[0] == 1:  # (value,)
                    value_tensor = value_tensor.unsqueeze(0)  # make it (1, value)
                else:  # (batch,)
                    value_tensor = value_tensor.unsqueeze(-1)  # make it (batch, 1)
            elif value_tensor.ndim == 2:  # (batch, vector_dim)
                # For vector features like stats_normalized, we need to ensure the batch dimension is correct
                if batch_shape is not None and value_tensor.shape[0] != batch_shape[0]:
                    # If we have a vector feature with a different batch size, we need to reshape it
                    value_tensor = value_tensor.reshape(batch_shape[0], -1)
            else:
                raise ValueError(f"Unexpected tensor dimension {value_tensor.ndim} for feature '{key}'")

            # Track batch shape for consistency
            current_batch_shape = value_tensor.shape[:-1]
            if batch_shape is None:
                batch_shape = current_batch_shape
            elif batch_shape != current_batch_shape:
                # For vector features, we'll reshape to match the batch dimension
                if len(current_batch_shape) == 1 and len(batch_shape) == 1:
                    value_tensor = value_tensor.reshape(batch_shape[0], -1)
                else:
                    raise ValueError(
                        f"Inconsistent batch shapes found in {self.__class__.__name__}. "
                        f"Expected shape prefix {batch_shape} but got {current_batch_shape} "
                        f"for key '{key}' (tensor shape: {value_tensor.shape})."
                    )

            # For vector features, we need to ensure they are properly flattened
            if key in ['stats_normalized', 'boosts_normalized']:
                # These should be (batch, 6) tensors
                if value_tensor.shape[-1] != 6:
                    raise ValueError(f"Expected 6 values for {key}, got {value_tensor.shape[-1]}")
            elif key == 'pp_fractions':
                # This should be a (batch, 4) tensor
                if value_tensor.shape[-1] != 4:
                    raise ValueError(f"Expected 4 values for pp_fractions, got {value_tensor.shape[-1]}")
            elif key in ['status_effects', 'volatile_effects']:
                # These should be (batch, 1) tensors
                if value_tensor.shape[-1] != 1:
                    raise ValueError(f"Expected 1 value for {key}, got {value_tensor.shape[-1]}")

            numerical_values.append(value_tensor)

        if not numerical_values:
            raise ValueError("No numerical values were extracted. feature_keys might be misconfigured or features dict empty.")

        # Concatenate along the feature dimension
        try:
            combined_numerical = torch.cat(numerical_values, dim=-1)
        except RuntimeError as e:
            shapes = [t.shape for t in numerical_values]
            raise ValueError(
                f"Failed to concatenate numerical tensors for keys {self.feature_keys} "
                f"with shapes {shapes} in {self.__class__.__name__}. Ensure all numerical features can be concatenated. Error: {e}"
            ) from e

        # Project and normalize using the base class method
        output = self._project_and_norm(combined_numerical)
        return output