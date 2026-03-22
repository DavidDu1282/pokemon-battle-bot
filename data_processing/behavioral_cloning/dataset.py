"""
Dataset utilities for behavioral cloning from Pokemon battle replay data.
"""
import torch
from torch.utils.data import Dataset, DataLoader
from typing import List, Dict, Any, Tuple
from pathlib import Path
import pickle
import json
import logging

logger = logging.getLogger(__name__)


class PokemonBattleDataset(Dataset):
    """
    Dataset for behavioral cloning from parsed Pokemon battle replay data.
    
    Expects data in the format produced by the log parser with perspective-aware parsing.
    """
    
    def __init__(self, data_files: List[Path], perspective: str = "p1_perspective"):
        """
        Initialize the dataset.
        
        Args:
            data_files: List of paths to parsed replay data files
            perspective: Which perspective to use ("p1_perspective", "p2_perspective", "observer_perspective")
        """
        self.data_files = data_files
        self.perspective = perspective
        self.samples = []
        
        self._load_data()
    
    def _load_data(self):
        """Load and prepare the training samples from all data files."""
        logger.info(f"Loading {len(self.data_files)} data files for perspective: {self.perspective}")
        
        for file_path in self.data_files:
            try:
                with open(file_path, 'r') as f:
                    replay_data = json.load(f)
                
                if self.perspective not in replay_data:
                    logger.warning(f"Perspective {self.perspective} not found in {file_path}")
                    continue
                
                perspective_data = replay_data[self.perspective]
                
                # Extract (state, action) pairs from each decision point
                for decision_point in perspective_data:
                    state = decision_point['state']
                    action = decision_point['action']
                    
                    # Convert to format expected by the model
                    sample = {
                        'state': state,
                        'action': action,
                        'metadata': {
                            'file': str(file_path),
                            'turn': decision_point.get('turn', -1),
                            'player': decision_point.get('player', 'unknown')
                        }
                    }
                    
                    self.samples.append(sample)
                    
            except Exception as e:
                logger.error(f"Error loading {file_path}: {e}")
                continue
        
        logger.info(f"Loaded {len(self.samples)} training samples")
    
    def __len__(self) -> int:
        return len(self.samples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.samples[idx]


def create_dataloader(
    data_files: List[Path], 
    perspective: str = "p1_perspective",
    batch_size: int = 32,
    shuffle: bool = True,
    num_workers: int = 0
) -> DataLoader:
    """
    Create a DataLoader for behavioral cloning training.
    
    Args:
        data_files: List of paths to parsed replay data files
        perspective: Which perspective to use
        batch_size: Batch size for training
        shuffle: Whether to shuffle the data
        num_workers: Number of worker processes for data loading
    
    Returns:
        DataLoader configured for the dataset
    """
    dataset = PokemonBattleDataset(data_files, perspective)
    
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_battle_data
    )


class BehavioralCloningDataset(Dataset):
    """
    Enhanced dataset for behavioral cloning with state converter support.
    """
    
    def __init__(self, examples: List[Dict], state_converter, vocabularies: Dict[str, Dict]):
        """
        Initialize the dataset.
        
        Args:
            examples: List of training examples with 'state', 'action', 'perspective', etc.
            state_converter: StateConverter instance for processing states/actions
            vocabularies: Dict mapping perspective -> action vocabulary
        """
        self.examples = examples
        self.state_converter = state_converter
        self.vocabularies = vocabularies
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        example = self.examples[idx]
        
        try:
            # Get perspective-specific vocabulary
            perspective = example['perspective']
            vocab = self.vocabularies.get(perspective, {})
            
            # Convert action to string and get vocabulary index
            state = example['state']
            action_str = self.state_converter.action_to_string(example['action'], state, perspective)
            action_idx = vocab.get(action_str, vocab.get('<UNK>', 0))
            
            # Convert state to dictionary if it's a FullParsedState object
            if hasattr(state, 'to_dict'):
                state = state.to_dict()
            
            return {
                'state': state,
                'action_idx': action_idx,
                'action_str': action_str,
                'perspective': perspective,
                'battle_id': example.get('battle_id', ''),
                'rating': example.get('rating', 0)
            }
        
        except Exception as e:
            logger.error(f"Error processing example {idx}: {e}")
            # Return a default/dummy example
            state = example['state']
            if hasattr(state, 'to_dict'):
                state = state.to_dict()
            
            return {
                'state': state,
                'action_idx': 0,
                'action_str': '<UNK>',
                'perspective': example.get('perspective', 'p1_perspective'),
                'battle_id': example.get('battle_id', ''),
                'rating': example.get('rating', 0)
            }


def collate_behavioral_cloning_data(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for behavioral cloning data that handles complex nested structures.
    
    Args:
        batch: List of samples from the BehavioralCloningDataset
    
    Returns:
        Batched data dictionary with proper handling of nested structures
    """
    # Extract each field separately to avoid PyTorch's default collation issues
    states = [sample['state'] for sample in batch]
    action_indices = [sample['action_idx'] for sample in batch]
    action_strings = [sample['action_str'] for sample in batch]
    perspectives = [sample['perspective'] for sample in batch]
    battle_ids = [sample['battle_id'] for sample in batch]
    ratings = [sample['rating'] for sample in batch]
    
    return {
        'state': states,  # Keep as list - will be processed by trainer
        'action_idx': action_indices,
        'action_str': action_strings,
        'perspective': perspectives,
        'battle_id': battle_ids,
        'rating': ratings
    }


def collate_battle_data(batch: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Custom collate function for batching Pokemon battle data.
    
    Args:
        batch: List of samples from the dataset
    
    Returns:
        Batched data dictionary
    """
    # This will need to be implemented based on how the GameStateInputProcessor
    # expects the data to be formatted
    
    states = [sample['state'] for sample in batch]
    actions = [sample['action'] for sample in batch]
    metadata = [sample['metadata'] for sample in batch]
    
    return {
        'states': states,
        'actions': actions,
        'metadata': metadata
    } 