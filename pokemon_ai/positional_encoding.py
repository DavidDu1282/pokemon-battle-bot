# pokemon_ai/positional_encoding.py
import torch
import torch.nn as nn
import math

class PositionalEncoding(nn.Module):
    """Injects positional information into the input embeddings via a sinusoidal pattern."""

    def __init__(self, d_model: int, dropout: float = 0.1, max_len: int = 5000):
        """
        Args:
            d_model: The embedding dimension.
            dropout: The dropout probability.
            max_len: The maximum sequence length.
        """
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        position = torch.arange(max_len).unsqueeze(1) # [max_len, 1]
        div_term = torch.exp(torch.arange(0, d_model, 2) * (-math.log(10000.0) / d_model)) # [d_model / 2]
        pe = torch.zeros(max_len, 1, d_model) # [max_len, 1, d_model]

        # Apply sin to even indices in the tensor; 2i
        pe[:, 0, 0::2] = torch.sin(position * div_term)
        # Apply cos to odd indices in the tensor; 2i+1
        pe[:, 0, 1::2] = torch.cos(position * div_term)

        # Register 'pe' as a buffer, not a parameter. Buffers are saved in state_dict
        # but are not updated by the optimizer.
        self.register_buffer('pe', pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: Tensor, shape [batch_size, seq_len, embedding_dim]
               (Note: PyTorch Transformer expects [seq_len, batch_size, embedding_dim],
                so ensure input matches or transpose before/after)

        Returns:
            Tensor with positional encoding added, shape [batch_size, seq_len, embedding_dim]
        """
        # Assume x is [batch_size, seq_len, embedding_dim]
        # We need pe slice of shape [1, seq_len, embedding_dim] to broadcast
        pe_slice = self.pe[:x.size(1), 0, :].unsqueeze(0) # Slice to seq_len, keep dim, add batch dim

        # If Transformer expects [seq_len, batch_size, embedding_dim], adjust here:
        # pe_slice = self.pe[:x.size(0), :] # Assuming x is [seq_len, batch_size, embedding_dim]
        # x = x + pe_slice
        # return self.dropout(x)

        # For batch_first=True convention: [batch_size, seq_len, embedding_dim]
        x = x + pe_slice
        return self.dropout(x)
