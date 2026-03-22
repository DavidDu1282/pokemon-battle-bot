from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings
import torch.nn as nn
import torch
from typing import Dict, Any

class BehavioralCloningModel(nn.Module):
    """
    A model for behavioral cloning that combines the game state processor
    and a transformer model to predict a single action from a unified vocabulary.
    """
    def __init__(self,
                 d_model: int,
                 nhead: int,
                 num_encoder_layers: int,
                 dim_feedforward: int,
                 output_dim: int, # This is the size of the action vocabulary
                 max_seq_len: int):
        super().__init__()
        self.d_model = d_model
        
        # 1. Input Processor
        # This module converts the raw dictionary state into a tensor sequence
        self.input_processor = GameStateInputProcessor(d_model=d_model, max_seq_len=max_seq_len)
        
        # 2. Core Transformer Encoder
        # We reuse the RL transformer's encoder part, as it's great for processing the state
        self.transformer = PokemonActionTransformer(
            d_model=d_model,
            nhead=nhead,
            num_encoder_layers=num_encoder_layers,
            dim_feedforward=dim_feedforward,
            max_seq_len=max_seq_len,
            # The action heads of this model will not be used directly
        )
        
        # 3. Final Action Prediction Head
        # This layer maps the transformer's output to the size of our action vocabulary
        self.action_head = nn.Linear(d_model, output_dim)
        
        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.action_head.bias.data.zero_()
        self.action_head.weight.data.uniform_(-initrange, initrange)

    def forward(self, state_dicts: list[Dict[str, Any]]) -> torch.Tensor:
        """
        Performs a forward pass from a BATCH of raw state dictionaries to action logits.
        
        Args:
            state_dicts: A LIST of raw dictionaries representing the game states in a batch.
                        
        Returns:
            A tensor of logits over the action vocabulary. Shape: [batch_size, output_dim]
        """
        device = next(self.parameters()).device
        
        # Step 1: Process each state dict in the batch and stack them
        batch_tensors = []
        for state_dict in state_dicts:
            # The input processor returns a [1, seq_len, d_model] tensor for a single state
            processed_sequence = self.input_processor(state_dict, device=device)
            batch_tensors.append(processed_sequence)
        
        # Stack to create a batch -> [batch_size, max_seq_len, d_model]
        processed_sequence = torch.cat(batch_tensors, dim=0)
        
        # Step 2: Pass the batched sequence through the transformer encoder
        src = processed_sequence * torch.sqrt(torch.tensor(self.d_model, dtype=torch.float32))
        src = self.transformer.pos_encoder(src)
        
        # Create a padding mask based on the input processor's logic
        num_content_tokens = 0
        for _, count in self.input_processor.token_structure:
            if _ != 'pad':
                num_content_tokens += count
        
        src_key_padding_mask = torch.zeros(processed_sequence.shape[0], processed_sequence.shape[1], dtype=torch.bool, device=device)
        if num_content_tokens < processed_sequence.shape[1]:
            src_key_padding_mask[:, num_content_tokens:] = True
            
        memory = self.transformer.transformer_encoder(
            src,
            src_key_padding_mask=src_key_padding_mask
        )
        # -> memory shape: [batch_size, max_seq_len, d_model]

        # Use the output corresponding to the first token ([CLS]) for the decision
        pooled_output = memory[:, 0, :] # -> Shape: [batch_size, d_model]
        
        # Step 3: Get the final action logits
        action_logits = self.action_head(pooled_output) # -> Shape: [batch_size, output_dim]
        
        return action_logits 