from .positional_encoding import PositionalEncoding
from .config import MAX_SEQ_LEN,  NUM_BASE_ACTIONS, NUM_GIMMICK_CHOICES
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional

# --- Multi-Head Transformer Model ---
class PokemonActionTransformer(nn.Module):
    """
    Transformer Encoder model for Pokemon battle state processing.
    Outputs logits for a multi-component action:
    1. Base Action (Move/Switch)
    2. Use Mega Evolution? (Yes/No)
    3. Use Z-Move? (Yes/No)
    4. Use Dynamax/Max Move? (Yes/No)
    5. Use Terastallize? (Yes/No)

    Assumes input `src` is already embedded.
    Uses the output corresponding to the first token (e.g., a [CLS] token)
    as the pooled representation for the final decision layers.
    """
    def __init__(self,
                d_model: int,        # Embedding dimension
                nhead: int,          # Number of attention heads
                num_encoder_layers: int,
                dim_feedforward: int,
                dropout: float = 0.1,
                activation: str = "relu",
                max_seq_len: int = MAX_SEQ_LEN,
                num_base_actions: int = NUM_BASE_ACTIONS,
                num_gimmick_choices: int = NUM_GIMMICK_CHOICES):
        super().__init__()
        self.d_model = d_model
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        encoder_norm = nn.LayerNorm(d_model)

        # Standard Transformer Encoder Layer
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True # Crucial: assumes input shape [batch, seq, features]
        )
        # Stacking multiple encoder layers
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers,
            norm=encoder_norm
        )

        # --- Output Heads ---
        # Takes the pooled output (e.g., [CLS] token embedding) and projects it
        self.base_action_head = nn.Linear(d_model, num_base_actions)
        self.mega_head = nn.Linear(d_model, num_gimmick_choices)
        self.z_move_head = nn.Linear(d_model, num_gimmick_choices)
        self.dynamax_head = nn.Linear(d_model, num_gimmick_choices)
        self.tera_head = nn.Linear(d_model, num_gimmick_choices)

        # Value head for PPO
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )

        self.init_weights()

    def init_weights(self) -> None:
        # Initialize weights for the linear layers
        initrange = 0.1
        self.base_action_head.bias.data.zero_()
        self.base_action_head.weight.data.uniform_(-initrange, initrange)
        self.mega_head.bias.data.zero_()
        self.mega_head.weight.data.uniform_(-initrange, initrange)
        self.z_move_head.bias.data.zero_()
        self.z_move_head.weight.data.uniform_(-initrange, initrange)
        self.dynamax_head.bias.data.zero_()
        self.dynamax_head.weight.data.uniform_(-initrange, initrange)
        self.tera_head.bias.data.zero_()
        self.tera_head.weight.data.uniform_(-initrange, initrange)

    def forward(self, src: torch.Tensor, src_mask: torch.Tensor = None, src_key_padding_mask: torch.Tensor = None) -> dict[str, torch.Tensor]:
        """
        Args:
            src: Input sequence tensor, shape [batch_size, seq_len, d_model].
                 Assumes features are already embedded. The first token (src[:, 0, :])
                 is often used as the aggregate representation ([CLS] token).
            src_mask: Mask for the sequence itself (e.g., for causal masking, not typical for encoders).
                      Shape [seq_len, seq_len].
            src_key_padding_mask: Mask indicating padded elements in the input sequence.
                                  Shape [batch_size, seq_len]. True/1 indicates padded.

        Returns:
            A dictionary containing the logits for each action component:
            {
                "base_action": Tensor[batch_size, num_base_actions],
                "mega": Tensor[batch_size, num_gimmick_choices],
                "z_move": Tensor[batch_size, num_gimmick_choices],
                "dynamax": Tensor[batch_size, num_gimmick_choices],
                "tera": Tensor[batch_size, num_gimmick_choices]
            }
        """
        # 1. Add positional encoding
        src = src * math.sqrt(self.d_model) # Scale embedding (common practice)
        src = self.pos_encoder(src)

        # 2. Pass through Transformer Encoder
        # src_mask and src_key_padding_mask are passed directly
        memory = self.transformer_encoder(
            src,
            mask=src_mask,
            src_key_padding_mask=src_key_padding_mask
        )
        # memory shape: [batch_size, seq_len, d_model]

        # 3. Pool the output sequence
        # We'll use the representation of the *first* token in the sequence
        # This assumes your input processor places a special token (like [CLS])
        # at the beginning, intended to capture the overall state context.
        # Alternative: Mean pooling over the sequence (excluding padding).
        pooled_output = memory[:, 0, :] # Shape: [batch_size, d_model]

        # If using mean pooling:
        # if src_key_padding_mask is not None:
        #     # Invert mask: True where not padded
        #     non_padding_mask = ~src_key_padding_mask # Shape [batch, seq]
        #     # Count non-padded items per batch element
        #     seq_len_actual = non_padding_mask.sum(dim=1, keepdim=True) # Shape [batch, 1]
        #     # Zero out padded elements in memory
        #     memory = memory * non_padding_mask.unsqueeze(-1) # Broadcast mask to d_model dim
        #     # Sum across sequence length and divide by actual length
        #     pooled_output = memory.sum(dim=1) / seq_len_actual.clamp(min=1) # Avoid division by zero
        # else:
        #     pooled_output = memory.mean(dim=1) # Simple mean if no padding

        # 4. Pass pooled output through each head
        base_action_logits = self.base_action_head(pooled_output)
        mega_logits = self.mega_head(pooled_output)
        z_move_logits = self.z_move_head(pooled_output)
        dynamax_logits = self.dynamax_head(pooled_output)
        tera_logits = self.tera_head(pooled_output)

        return {
            "base_action": base_action_logits,
            "mega": mega_logits,
            "z_move": z_move_logits,
            "dynamax": dynamax_logits,
            "tera": tera_logits
        }

    def get_value(self, x: torch.Tensor) -> torch.Tensor:
        """
        Get the value prediction for a state.
        
        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            
        Returns:
            Value prediction tensor of shape [batch_size, 1]
        """
        # Pass through transformer
        x = self.transformer_encoder(x)
        
        # Use the [CLS] token for value prediction
        cls_token = x[:, 0, :]
        
        # Get value prediction
        value = self.value_head(cls_token)
        
        return value

# --- Example Usage ---
if __name__ == '__main__':
    D_MODEL = 256 # Embedding dimension
    NHEAD = 4     # Number of heads
    NUM_LAYERS = 2 # Number of encoder layers
    DIM_FF = 256  # Feedforward dimension
    MAX_LEN = 50  # Max sequence length
    BATCH_SIZE = 4

    model = PokemonActionTransformer(
        d_model=D_MODEL,
        nhead=NHEAD,
        num_encoder_layers=NUM_LAYERS,
        dim_feedforward=DIM_FF,
        max_seq_len=MAX_LEN
    )

    # Create dummy input (already embedded)
    # Shape: [batch_size, seq_len, d_model
    dummy_input = torch.rand(BATCH_SIZE, MAX_LEN, D_MODEL)

    # Create dummy padding mask (e.g., last 10 elements are padded for first batch item)
    dummy_padding_mask = torch.zeros(BATCH_SIZE, MAX_LEN, dtype=torch.bool)
    dummy_padding_mask[0, -10:] = True
    dummy_padding_mask[1, -5:] = True # Pad last 5 for second batch item

    # Forward pass
    output_logits = model(dummy_input, src_key_padding_mask=dummy_padding_mask)

    # Print shapes of the output logits
    print("Output Logits Shapes:")
    for key, value in output_logits.items():
        print(f"- {key}: {value.shape}")

    # Example: Get probabilities (apply softmax to each head's logits)
    base_action_probs = F.softmax(output_logits["base_action"], dim=-1)
    mega_probs = F.softmax(output_logits["mega"], dim=-1) # Prob of Yes/No
    # ... and so on for other gimmicks

    print("\nExample Base Action Probabilities (first batch item):")
    print(base_action_probs[0])
    print("\nExample Mega Probabilities (first batch item):")
    print(mega_probs[0]) # Index 0: Prob(No), Index 1: Prob(Yes)