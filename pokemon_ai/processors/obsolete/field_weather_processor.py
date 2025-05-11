# pokemon_ai/processors/field_weather_processor.py
import torch
import torch.nn as nn
from typing import List, Dict, Optional

from ..base_processor import BaseProcessor
from ..numerical_processor import NumericalProcessor
from ..categorical_processor import CategoricalProcessor, CategoricalFeatureConfig
from ... import config # To hint at where config values might come from

class FieldAndWeatherProcessor(BaseProcessor):
    """
    Processes field and weather features by potentially combining outputs
    from a NumericalProcessor and a CategoricalProcessor.

    This processor is designed to be flexible. It instantiates internal
    NumericalProcessor and/or CategoricalProcessor based on provided
    configurations. Their outputs are concatenated and then projected to
    the final `d_model` dimension.
    """
    def __init__(self,
                 d_model: int,
                 # Config for CategoricalProcessor component
                 categorical_configs: Optional[List[CategoricalFeatureConfig]] = None,
                 d_model_categorical: Optional[int] = None,
                 # Config for NumericalProcessor component
                 numerical_keys: Optional[List[str]] = None,
                 d_model_numerical: Optional[int] = None
                ):
        """
        Initializes the FieldAndWeatherProcessor.

        Args:
            d_model: The target dimension for the final output embedding.
            categorical_configs: List of configurations for categorical features.
                                 If provided, `d_model_categorical` must also be set.
            d_model_categorical: Output dimension for the internal CategoricalProcessor.
            numerical_keys: List of keys for numerical features.
                            If provided, `d_model_numerical` must also be set.
            d_model_numerical: Output dimension for the internal NumericalProcessor.

        Raises:
            ValueError: If configurations are inconsistent (e.g., providing
                        configs without specifying component d_model, or no
                        components are configured).
        """
        super().__init__(d_model) # For the final projection layer

        self.cat_processor: Optional[CategoricalProcessor] = None
        self.num_processor: Optional[NumericalProcessor] = None
        
        actual_combined_input_dim = 0

        if categorical_configs:
            if d_model_categorical is None or d_model_categorical <= 0:
                raise ValueError(
                    "If categorical_configs are provided, d_model_categorical must be a positive integer."
                )
            self.cat_processor = CategoricalProcessor(
                d_model=d_model_categorical,
                feature_configs=categorical_configs
            )
            actual_combined_input_dim += d_model_categorical
        elif d_model_categorical is not None:
            # Provided d_model_categorical but no configs
            raise ValueError("d_model_categorical is set, but categorical_configs is missing.")


        if numerical_keys:
            if d_model_numerical is None or d_model_numerical <= 0:
                raise ValueError(
                    "If numerical_keys are provided, d_model_numerical must be a positive integer."
                )
            self.num_processor = NumericalProcessor(
                d_model=d_model_numerical,
                feature_keys=numerical_keys
            )
            actual_combined_input_dim += d_model_numerical
        elif d_model_numerical is not None:
            # Provided d_model_numerical but no keys
            raise ValueError("d_model_numerical is set, but numerical_keys is missing.")

        if actual_combined_input_dim == 0:
            raise ValueError(
                f"{self.__class__.__name__} must be configured with at least one "
                "component (categorical or numerical)."
            )

        # Initialize the final projection layer from BaseProcessor
        # This layer will project the concatenated outputs (totaling actual_combined_input_dim)
        # to the final 'd_model'.
        self._initialize_projection(actual_combined_input_dim)

    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Processes features through configured categorical and numerical sub-processors,
        concatenates their outputs, and then projects to `d_model`.

        Args:
            features: A dictionary containing tensor features. Must include
                      entries for all keys required by the configured
                      CategoricalProcessor and NumericalProcessor.

        Returns:
            A tensor of shape (batch_size, d_model) or (d_model,) after
            all processing and final projection.

        Raises:
            RuntimeError: If called when no sub-processors are configured (should be
                          prevented by __init__).
            KeyError/TypeError/ValueError: From sub-processors if input 'features'
                                           are missing or malformed.
        """
        processed_outputs: List[torch.Tensor] = []

        if self.cat_processor:
            processed_outputs.append(self.cat_processor(features))
        
        if self.num_processor:
            processed_outputs.append(self.num_processor(features))

        if not processed_outputs:
            # This state should be prevented by the __init__ checks.
            raise RuntimeError(
                f"{self.__class__.__name__} was called in a state with no active sub-processors. "
                "This indicates an initialization issue."
            )

        # Concatenate outputs from sub-processors
        if len(processed_outputs) == 1:
            combined_representation = processed_outputs[0]
        else:
            try:
                combined_representation = torch.cat(processed_outputs, dim=-1)
            except RuntimeError as e:
                shapes = [t.shape for t in processed_outputs]
                raise ValueError(
                    f"Failed to concatenate outputs from sub-processors in {self.__class__.__name__} "
                    f"with shapes {shapes}. Error: {e}"
                ) from e
        
        # Apply final projection and normalization
        output = self._project_and_norm(combined_representation)
        return output
