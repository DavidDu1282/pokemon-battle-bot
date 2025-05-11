# pokemon_ai/processors/base_processor.py
import torch
import torch.nn as nn
from abc import ABC, abstractmethod
from typing import Dict

class BaseProcessor(nn.Module, ABC):
    """
    Abstract base class for feature processors.

    Ensures a consistent interface for processing diverse input features
    (e.g., moves, pokemon stats, field state) and projecting them into
    a common embedding dimension (`d_model`).

    Subclasses must implement the `forward` method to perform the
    feature-specific processing and combination. The final projection
    to `d_model` and layer normalization are handled by the
    `_project_and_norm` method provided by this base class.
    """
    def __init__(self, d_model: int):
        """
        Initializes the BaseProcessor.

        Args:
            d_model: The target dimension for the output embeddings.
        """
        super().__init__()
        if not isinstance(d_model, int) or d_model <= 0:
            raise ValueError("d_model must be a positive integer.")
        self.d_model = d_model
        # Initialize projection and layer_norm as None, will be created lazily
        # during the first call to _project_and_norm.
        self.projection: nn.Linear | None = None
        self.layer_norm: nn.LayerNorm | None = None

    @abstractmethod
    def forward(self, features: Dict[str, torch.Tensor]) -> torch.Tensor:
        """
        Processes input features specific to the processor subclass.

        This method should take a dictionary of tensors (`features`),
        extract relevant information, potentially pass them through
        embeddings or other layers, combine them into a single tensor,
        and return that tensor. The returned tensor will then typically
        be passed to `_project_and_norm`.

        Args:
            features: A dictionary containing relevant tensor features
                      for the specific domain (e.g., move features,
                      pokemon features).

        Returns:
            A tensor representing the combined features, ready for
            projection and normalization. The shape should typically be
            (batch_size, feature_dim) or (feature_dim,) if batch_size is 1.
        """
        # This method must be implemented by subclasses.
        # Example implementation sketch (Do not call super().forward()):
        #   embeddings = self.embedding_layer(features['some_key')
        #   processed_numeric = self.linear_layer(features['other_key'])
        #   combined = torch.cat([embeddings, processed_numeric], dim=-1)
        #   return combined
        raise NotImplementedError("Subclasses must implement the forward method.")

    def _initialize_projection(self, input_dim: int):
        """
        Initializes the projection layer and layer normalization.
        This method MUST be called by subclasses in their __init__
        after they determine the total input dimension to this projection.

        Args:
            input_dim: The total dimension of the concatenated features
                       before projection.
        
        Raises:
            ValueError: If input_dim is not positive.
        """
        if not isinstance(input_dim, int) or input_dim <= 0:
            raise ValueError(
                f"Input dimension for projection must be a positive integer, "
                f"got {input_dim} (type: {type(input_dim)}) in {self.__class__.__name__}."
            )
        self.projection = nn.Linear(input_dim, self.d_model)
        self.layer_norm = nn.LayerNorm(self.d_model)

    def _project_and_norm(self, x: torch.Tensor) -> torch.Tensor:
        """
        Applies the projection layer and layer normalization.

        Args:
            x: The input tensor after feature processing and concatenation.
               Shape: (..., input_dim)

        Returns:
            A tensor of shape (..., d_model).
            
        Raises:
            RuntimeError: If _initialize_projection was not called or failed.
        """
        if not isinstance(self.projection, nn.Linear) or \
           not isinstance(self.layer_norm, nn.LayerNorm):
            raise RuntimeError(
                f"_initialize_projection must be successfully called in {self.__class__.__name__} "
                f"before _project_and_norm. Ensure input_dim to _initialize_projection is positive. "
                f"Current projection type: {type(self.projection)}, "
                f"Current layer_norm type: {type(self.layer_norm)}"
            )
        
        projected = self.projection(x)
        normalized = self.layer_norm(projected)
        return normalized

    def _get_target_device(self) -> torch.device:
        """Helper to determine the target device, checking layers first."""
        # If layers exist, use their device (most reliable)
        if self.projection is not None:
            return self.projection.weight.device
        # Fallback: Check if any *other* parameters exist (e.g., embeddings in subclass)
        elif len(list(self.parameters())) > 0:
            return next(self.parameters()).device
        # Worst case: Layers not initialized, no other params.
        # Defaulting to CPU. Add warning.
        else:
            print(f"Warning: Could not determine target device in {self.__class__.__name__} "
                f"(projection layer not initialized, no parameters found). Defaulting to CPU.")
            return torch.device('cpu')

    def __call__(self, *args, **kwargs):
        # Ensure nn.Module's __call__ is used correctly
        return super().__call__(*args, **kwargs)

    def _get_expected_device(self) -> torch.device:
        """
        Gets the device the model parameters are on.
        Returns cpu if no parameters exist.
        """
        if len(list(self.parameters())) > 0:
            return next(self.parameters()).device
        return torch.device('cpu')
