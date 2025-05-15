# transformer.py

from .positional_encoding import PositionalEncoding
# Make sure config imports all necessary constants
from pokemon_ai.config.settings import MAX_SEQ_LEN,  NUM_BASE_ACTIONS, NUM_GIMMICK_CHOICES, D_MODEL, N_HEAD, NUM_ENCODER_LAYERS, DIM_FEEDFORWARD, DROPOUT
import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Dict, Optional, Tuple, Union # Import Tuple and Union

# --- Multi-Head Transformer Model ---
class PokemonActionTransformer(nn.Module):
    """
    Transformer Encoder model for Pokemon battle state processing.
    Outputs logits (and optionally probabilities) for a multi-component action.
    Uses the output corresponding to the first token ([CLS]) for decisions.
    """
    def __init__(self,
                 d_model: int = D_MODEL, # Default from config
                 nhead: int = N_HEAD, # Default from config
                 num_encoder_layers: int = NUM_ENCODER_LAYERS, # Default from config
                 dim_feedforward: int = DIM_FEEDFORWARD, # Default from config
                 dropout: float = DROPOUT, # Default from config
                 activation: str = "relu",
                 max_seq_len: int = MAX_SEQ_LEN, # Default from config
                 num_base_actions: int = NUM_BASE_ACTIONS, # Default from config
                 num_gimmick_choices: int = NUM_GIMMICK_CHOICES): # Default from config
        super().__init__()
        self.d_model = d_model
        self.pos_encoder = PositionalEncoding(d_model, dropout, max_seq_len)
        encoder_norm = nn.LayerNorm(d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation=activation,
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_encoder_layers,
            norm=encoder_norm
        )

        # Output Heads
        self.base_action_head = nn.Linear(d_model, num_base_actions)
        self.mega_head = nn.Linear(d_model, num_gimmick_choices)
        self.z_move_head = nn.Linear(d_model, num_gimmick_choices)
        self.dynamax_head = nn.Linear(d_model, num_gimmick_choices)
        self.tera_head = nn.Linear(d_model, num_gimmick_choices)

        # Value head
        self.value_head = nn.Sequential(
            nn.Linear(d_model, d_model // 2),
            nn.ReLU(),
            nn.Linear(d_model // 2, 1)
        )

        self.init_weights()

    def init_weights(self) -> None:
        initrange = 0.1
        # Initialize action heads
        for head in [self.base_action_head, self.mega_head, self.z_move_head, self.dynamax_head, self.tera_head]:
             head.bias.data.zero_()
             head.weight.data.uniform_(-initrange, initrange)
        # Initialize value head
        for layer in self.value_head:
            if isinstance(layer, nn.Linear):
                layer.bias.data.zero_()
                layer.weight.data.uniform_(-initrange, initrange)


    # MODIFIED forward method
    def forward(self,
                src: torch.Tensor,
                src_mask: torch.Tensor = None,
                src_key_padding_mask: torch.Tensor = None,
                return_probs: bool = False # Add flag to return probabilities
               ) -> Union[Dict[str, torch.Tensor], Tuple[Dict[str, torch.Tensor], Dict[str, torch.Tensor]]]:
        """
        Args:
            src: Input sequence tensor, shape [batch_size, seq_len, d_model].
            src_mask: Mask for sequence elements, shape [seq_len, seq_len].
            src_key_padding_mask: Mask for padded elements, shape [batch_size, seq_len].
            return_probs: If True, also return a dictionary of probabilities (softmax applied to logits).

        Returns:
            If return_probs is False:
                A dictionary containing the logits for each action component.
            If return_probs is True:
                A tuple containing two dictionaries: (action_logits, action_probabilities).
        """
        # 1. Positional Encoding and Scaling
        src = src * math.sqrt(self.d_model)
        src = self.pos_encoder(src)

        # 2. Transformer Encoder
        memory = self.transformer_encoder(
            src,
            mask=src_mask,
            src_key_padding_mask=src_key_padding_mask
        )
        # memory shape: [batch_size, seq_len, d_model]

        # 3. Pool Output (using [CLS] token - first token)
        pooled_output = memory[:, 0, :] # Shape: [batch_size, d_model]

        # 4. Calculate Logits
        base_action_logits = self.base_action_head(pooled_output)
        mega_logits = self.mega_head(pooled_output)
        z_move_logits = self.z_move_head(pooled_output)
        dynamax_logits = self.dynamax_head(pooled_output)
        tera_logits = self.tera_head(pooled_output)

        logits_dict = {
            "base_action": base_action_logits,
            "mega": mega_logits,
            "z_move": z_move_logits,
            "dynamax": dynamax_logits,
            "tera": tera_logits
        }

        # 5. Calculate Probabilities if requested
        if return_probs:
            probs_dict = {
                key: F.softmax(logits, dim=-1)
                for key, logits in logits_dict.items()
            }
            return logits_dict, probs_dict
        else:
            return logits_dict

    def get_value(self, x: torch.Tensor, src_key_padding_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """
        Get the value prediction for a state. Applies positional encoding and encoder.
        Accepts padding mask.

        Args:
            x: Input tensor of shape [batch_size, seq_len, d_model]
            src_key_padding_mask: Optional mask for padded elements [batch_size, seq_len].

        Returns:
            Value prediction tensor of shape [batch_size, 1]
        """
        # Apply positional encoding and scaling (consistent with forward pass)
        x = x * math.sqrt(self.d_model)
        x = self.pos_encoder(x)

        # Pass through transformer encoder
        memory = self.transformer_encoder(
            x,
            src_key_padding_mask=src_key_padding_mask # Pass mask if provided
        )

        # Use the [CLS] token (first token) for value prediction
        cls_token = memory[:, 0, :]

        # Get value prediction
        value = self.value_head(cls_token)

        return value.squeeze(-1) # Return shape [batch_size] consistent with PPO usage

# --- Example Usage ---
if __name__ == '__main__':
    # Use constants from config if available, otherwise define locally
    try:
        from .config import D_MODEL, N_HEAD, NUM_ENCODER_LAYERS, DIM_FEEDFORWARD, MAX_SEQ_LEN
    except ImportError:
        D_MODEL = 256 # Embedding dimension
        N_HEAD = 4     # Number of heads
        NUM_ENCODER_LAYERS = 2 # Number of encoder layers
        DIM_FEEDFORWARD = 256  # Feedforward dimension
        MAX_SEQ_LEN = 50  # Max sequence length

    BATCH_SIZE = 4

    model = PokemonActionTransformer(
        d_model=D_MODEL,
        nhead=N_HEAD,
        num_encoder_layers=NUM_ENCODER_LAYERS,
        dim_feedforward=DIM_FEEDFORWARD,
        max_seq_len=MAX_SEQ_LEN
        # num_base_actions and num_gimmick_choices will use defaults from config
    )

    dummy_input = torch.rand(BATCH_SIZE, MAX_SEQ_LEN, D_MODEL)
    dummy_padding_mask = torch.zeros(BATCH_SIZE, MAX_SEQ_LEN, dtype=torch.bool)
    dummy_padding_mask[0, -10:] = True
    dummy_padding_mask[1, -5:] = True

    # --- Get only logits ---
    output_logits = model(dummy_input, src_key_padding_mask=dummy_padding_mask, return_probs=False)
    print("--- Output Logits Only ---")
    print("Type:", type(output_logits))
    print("Logits Shapes:")
    for key, value in output_logits.items():
        print(f"- {key}: {value.shape}")

    # --- Get both logits and probabilities ---
    output_logits_2, output_probs = model(dummy_input, src_key_padding_mask=dummy_padding_mask, return_probs=True)
    print("\n--- Output Logits and Probabilities ---")
    print("Type:", type((output_logits_2, output_probs)))
    print("\nLogits Shapes:")
    for key, value in output_logits_2.items():
        print(f"- {key}: {value.shape}")
    print("\nProbabilities Shapes:")
    for key, value in output_probs.items():
        print(f"- {key}: {value.shape}")

    print("\nExample Base Action Probabilities (first batch item):")
    print(output_probs["base_action"][0])
    print("\nExample Mega Probabilities (first batch item):")
    print(output_probs["mega"][0])

    # --- Get Value ---
    print("\n--- Get Value ---")
    value_pred = model.get_value(dummy_input, src_key_padding_mask=dummy_padding_mask)
    print("Value Prediction Shape:", value_pred.shape) # Should be [BATCH_SIZE]