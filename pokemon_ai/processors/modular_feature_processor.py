import torch
import torch.nn as nn
from typing import List, Dict, Optional

from .base_processor import BaseProcessor
from .numerical_processor import NumericalProcessor
from .categorical_processor import CategoricalProcessor, CategoricalFeatureConfig

class ModularFeatureProcessor(BaseProcessor):
    """
    Processes features related to a game entity (e.g., a Pokemon, a side,
    field/weather state) by combining outputs from a NumericalProcessor
    and/or a CategoricalProcessor.

    This processor handles various aspects of an entity.
    It instantiates internal NumericalProcessor and/or CategoricalProcessor
    based on provided configurations. Their outputs are concatenated and then
    projected to the final `d_model` dimension.
    """
    def __init__(self,
                 d_model: int,
                 entity_name: str,
                 # Option 1: Provide raw configs to build a new processor
                 categorical_configs: Optional[List[CategoricalFeatureConfig]] = None,
                 # Option 2: Provide a pre-built, shared processor instance
                 categorical_processor: Optional[CategoricalProcessor] = None,
                 d_model_categorical: Optional[int] = None,
                 # Config for NumericalProcessor component
                 numerical_keys: Optional[List[str]] = None,
                 d_model_numerical: Optional[int] = None
                ):
        """
        Initializes the ModularFeatureProcessor.

        Args:
            d_model: The target dimension for the final output embedding.
            entity_name: A string name for the entity this processor handles (e.g., "PlayerPokemon", "OpponentSide"), used for logging/errors.
            categorical_configs: List of configurations for categorical entity features.
                                 If provided, `d_model_categorical` must also be set.
            d_model_categorical: Output dimension for the internal CategoricalProcessor.
            numerical_keys: List of keys for numerical entity features.
                            If provided, `d_model_numerical` must also be set.
            d_model_numerical: Output dimension for the internal NumericalProcessor.

        Raises:
            ValueError: If configurations are inconsistent or no components are configured.
        """
        super().__init__(d_model) # For the final projection layer
        self.entity_name = entity_name

        self.cat_processor: Optional[CategoricalProcessor] = None
        self.num_processor: Optional[NumericalProcessor] = None
        self.categorical_configs = categorical_configs # Store for inspection
        
        actual_combined_input_dim = 0

        # --- Categorical Processor Setup ---
        if categorical_processor:
            # Use the provided shared instance
            self.cat_processor = categorical_processor
            self.categorical_configs = self.cat_processor.feature_configs
            actual_combined_input_dim += d_model_categorical
        elif categorical_configs:
            # Build a new instance from configs
            if d_model_categorical is None or d_model_categorical <= 0:
                raise ValueError(
                    f"If categorical_configs are provided for '{self.entity_name}' {self.__class__.__name__}, d_model_categorical must be a positive integer."
                )
            self.cat_processor = CategoricalProcessor(
                d_model=d_model_categorical,
                feature_configs=categorical_configs
            )
            actual_combined_input_dim += d_model_categorical
        elif d_model_categorical is not None:
            raise ValueError(f"d_model_categorical is set for '{self.entity_name}' {self.__class__.__name__}, but no categorical config or processor was provided.")

        if numerical_keys:
            if d_model_numerical is None or d_model_numerical <= 0:
                raise ValueError(
                    f"If numerical_keys are provided for '{self.entity_name}' {self.__class__.__name__}, d_model_numerical must be a positive integer."
                )
            self.num_processor = NumericalProcessor(
                d_model=d_model_numerical,
                feature_keys=numerical_keys
            )
            actual_combined_input_dim += d_model_numerical
        elif d_model_numerical is not None:
            raise ValueError(f"d_model_numerical is set for '{self.entity_name}' {self.__class__.__name__}, but numerical_keys is missing.")

        if actual_combined_input_dim == 0:
            raise ValueError(
                f"{self.__class__.__name__} for '{self.entity_name}' must be configured with at least one "
                "component (categorical or numerical)."
            )

        # Initialize the final projection layer from BaseProcessor
        self._initialize_projection(actual_combined_input_dim)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Processes entity features through configured sub-processors,
        concatenates their outputs, and then projects to `d_model`.

        Args:
            features: A dictionary containing tensor features for the entity.
                      Must include entries for all keys required by the configured
                      CategoricalProcessor and NumericalProcessor.

        Returns:
            A tensor of shape (batch_size, d_model) or (d_model,) after
            all processing and final projection.
        """
        processed_outputs: List[torch.Tensor] = []

        if self.cat_processor:
            cat_output = self.cat_processor(features)
            # Ensure categorical output has shape (batch_size, d_model_categorical)
            if cat_output.ndim == 3:
                cat_output = cat_output.squeeze(1)  # Remove the extra dimension
            processed_outputs.append(cat_output)
        
        if self.num_processor:
            num_output = self.num_processor(features)
            # Ensure numerical output has shape (batch_size, d_model_numerical)
            if num_output.ndim == 1:
                num_output = num_output.unsqueeze(0)  # Add batch dimension
            processed_outputs.append(num_output)

        if not processed_outputs:
            # This state should be prevented by the __init__ checks.
            raise RuntimeError(
                f"{self.__class__.__name__} for '{self.entity_name}' was called with no active sub-processors. "
                "This indicates an initialization issue."
            )

        if len(processed_outputs) == 1:
            combined_representation = processed_outputs[0]
        else:
            try:
                # Ensure all tensors have the same number of dimensions
                max_dims = max(t.ndim for t in processed_outputs)
                for i, tensor in enumerate(processed_outputs):
                    if tensor.ndim < max_dims:
                        # Add missing dimensions
                        for _ in range(max_dims - tensor.ndim):
                            tensor = tensor.unsqueeze(-1)
                        processed_outputs[i] = tensor
                combined_representation = torch.cat(processed_outputs, dim=-1)
            except RuntimeError as e:
                shapes = [t.shape for t in processed_outputs]
                raise ValueError(
                    f"Failed to concatenate outputs from sub-processors in {self.__class__.__name__} for '{self.entity_name}' "
                    f"with shapes {shapes}. Error: {e}"
                ) from e
        
        output = self._project_and_norm(combined_representation)
        
        return output
