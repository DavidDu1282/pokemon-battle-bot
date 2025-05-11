import torch
from .base_processor import BaseProcessor

class PaddingProcessor(BaseProcessor): 
    """A dummy processor that always returns a zero vector for PAD tokens.""" 
    def __init__(self, d_model: int):
        super().__init__(d_model)
        # No learnable parameters needed, but register a buffer for device tracking
        self.register_buffer('_dummy_buffer_for_device', torch.tensor(0.0), persistent=False)

    def forward(self, features: dict):
        # features will likely be an empty dict or None for PAD
        # Device should be inferred from the module's own device (via the dummy buffer)
        device = self._dummy_buffer_for_device.device
        return torch.zeros(self.d_model, device=device)