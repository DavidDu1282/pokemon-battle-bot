#!/usr/bin/env python3
"""
Utility to calculate and display the size of the Behavioral Cloning model.
"""
import sys
from pathlib import Path
from rich.console import Console
from rich.table import Table
import torch

# Add project root to path
project_root = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(project_root))

from pokemon_ai.models.behavioral_cloning import BehavioralCloningModel
from pokemon_ai.config import settings
from pokemon_ai.utils import utils

def calculate_model_size():
    """
    Instantiates the BC model and prints a detailed breakdown of its parameters.
    """
    console = Console()
    console.print("[bold cyan]Calculating Behavioral Cloning Model Size[/bold cyan]")

    # --- Instantiate the Model ---
    model = BehavioralCloningModel(
        d_model=settings.D_MODEL,
        nhead=settings.N_HEAD,
        num_encoder_layers=settings.NUM_ENCODER_LAYERS,
        dim_feedforward=settings.DIM_FEEDFORWARD,
        output_dim=9,  # 4 moves + 5 switches
        max_seq_len=settings.MAX_SEQ_LEN
    )

    # --- Create Table for Embedding Breakdown ---
    embed_table = Table(title="[bold yellow]Embedding Layer Parameter Breakdown[/bold yellow]")
    embed_table.add_column("Feature", style="cyan")
    embed_table.add_column("Vocab Size", justify="right", style="magenta")
    embed_table.add_column("Embedding Dim", justify="right", style="magenta")
    embed_table.add_column("Formula", justify="center", style="white")
    embed_table.add_column("Parameters", justify="right", style="green")

    total_embedding_params = 0
    moves_handled = False

    # We inspect the config of the categorical processor inside one of the modular processors
    # (they all share the same categorical config)
    cat_processor_configs = model.input_processor.active_pokemon_processor.categorical_configs

    for config in cat_processor_configs:
        feature_key = config['feature_key']
        vocab_size = config['num_embeddings']
        embed_dim = config['embedding_dim']

        # Handle the special case for moves just once
        if 'move' in feature_key:
            if not moves_handled:
                # Calculate params for all 4 move slots combined
                params = (vocab_size * embed_dim) * 4
                total_embedding_params += params
                formula = f"{vocab_size:,} * {embed_dim} * 4"
                embed_table.add_row("Moves (x4)", f"{vocab_size:,}", f"{embed_dim}", formula, f"{params:,}")
                moves_handled = True
            continue # Skip individual move entries

        # Handle all other features normally
        params = vocab_size * embed_dim
        total_embedding_params += params
        formula = f"{vocab_size:,} * {embed_dim}"
        feature_name = feature_key.replace('_id', '').replace('_', ' ').title()
        embed_table.add_row(feature_name, f"{vocab_size:,}", f"{embed_dim}", formula, f"{params:,}")

    # Add a footer for the total
    embed_table.add_row("[bold]Total Embedding Params[/bold]", "", "", "", f"[bold]{total_embedding_params:,}[/bold]")
    console.print(embed_table)


    # --- Create Table for Overall Breakdown ---
    table = Table(title="Overall Model Parameter Breakdown")
    table.add_column("Component", justify="left", style="cyan", no_wrap=True)
    table.add_column("Parameters", justify="right", style="green")

    total_params = 0
    param_breakdown = {}

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        num_params = param.numel()
        total_params += num_params
        
        component_name = name.split('.')[0]
        if component_name not in param_breakdown:
            param_breakdown[component_name] = 0
        param_breakdown[component_name] += num_params

    # --- Populate Overall Table ---
    input_processor_total = param_breakdown.get('input_processor', 0)
    table.add_row("Input Processor", f"{input_processor_total:,}")
    
    transformer_total = param_breakdown.get('transformer', 0)
    table.add_row("Transformer Encoder", f"{transformer_total:,}")

    action_head_total = param_breakdown.get('action_head', 0)
    table.add_row("Action Head", f"{action_head_total:,}")

    # --- Print Results ---
    console.print(table)
    console.print(f"\n[bold green]Total Trainable Parameters: {total_params:,}[/bold green]")

if __name__ == "__main__":
    calculate_model_size() 