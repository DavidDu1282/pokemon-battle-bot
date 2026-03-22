"""
Trainer for behavioral cloning from Pokemon battle replay data.
"""
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from typing import Dict, Any, Optional, List, Tuple
from pathlib import Path
import logging
import json
from datetime import datetime
import numpy as np

logger = logging.getLogger(__name__)


class BehavioralCloningTrainer:
    """
    Enhanced trainer for behavioral cloning with class-weighted loss to address
    the switch action imbalance problem.
    """
    
    def __init__(
        self,
        model: nn.Module,
        state_processor: nn.Module,
        device: torch.device,
        learning_rate: float = 1e-4,
        weight_decay: float = 1e-5,
        class_weights: Optional[Dict[str, float]] = None
    ):
        """
        Initialize the behavioral cloning trainer.
        
        Args:
            model: PokemonActionTransformer model to train
            state_processor: GameStateInputProcessor for processing states
            device: Device to train on (cpu/cuda)
            learning_rate: Learning rate for optimization
            weight_decay: Weight decay for regularization
            class_weights: Optional class weights for addressing action imbalance
        """
        self.model = model.to(device)
        self.state_processor = state_processor.to(device)
        self.device = device
        
        # Optimizer
        all_params = list(self.model.parameters()) + list(self.state_processor.parameters())
        self.optimizer = optim.AdamW(all_params, lr=learning_rate, weight_decay=weight_decay)
        
        # Class weights for addressing action imbalance
        self.class_weights = class_weights or self._get_default_class_weights()
        self.class_weight_tensor = self._create_class_weight_tensor()
        
        # Loss function with class weights
        self.criterion = nn.CrossEntropyLoss(weight=self.class_weight_tensor)
        
        # Training metrics
        self.metrics = {
            'train_loss': [],
            'val_loss': [],
            'train_accuracy': [],
            'val_accuracy': [],
            'move_accuracy': [],
            'switch_accuracy': [],
            'action_distribution': []
        }
        
    def _get_default_class_weights(self) -> Dict[str, float]:
        """
        Default class weights to address the action imbalance.
        
        Switch actions are much rarer than move actions, so we weight them higher.
        """
        return {
            'move_1': 1.0,
            'move_2': 1.0, 
            'move_3': 1.0,
            'move_4': 1.0,
            'switch_1': 3.0,  # Higher weight for switch actions
            'switch_2': 3.0,
            'switch_3': 3.0,
            'switch_4': 3.0,
            'switch_5': 3.0
        }
    
    def _create_class_weight_tensor(self) -> torch.Tensor:
        """Create tensor of class weights for loss function."""
        # Assume action vocabulary is ordered: move_1, move_2, move_3, move_4, switch_1, switch_2, switch_3, switch_4, switch_5
        weights = []
        for action in ['move_1', 'move_2', 'move_3', 'move_4', 'switch_1', 'switch_2', 'switch_3', 'switch_4', 'switch_5']:
            weights.append(self.class_weights.get(action, 1.0))
        
        return torch.tensor(weights, dtype=torch.float32, device=self.device)
    
    def calculate_action_distribution(self, dataloader: DataLoader) -> Dict[str, float]:
        """Calculate the distribution of actions in the dataset."""
        action_counts = {f'move_{i}': 0 for i in range(1, 5)}
        action_counts.update({f'switch_{i}': 0 for i in range(1, 6)})
        total_actions = 0
        
        with torch.no_grad():
            for batch in dataloader:
                if 'action_indices' in batch:
                    action_indices = batch['action_indices']
                    for idx in action_indices:
                        idx_val = idx.item() if isinstance(idx, torch.Tensor) else idx
                        if 0 <= idx_val < 4:
                            action_counts[f'move_{idx_val + 1}'] += 1
                        elif 4 <= idx_val < 9:
                            action_counts[f'switch_{idx_val - 3}'] += 1
                        total_actions += 1
        
        # Convert to percentages
        distribution = {}
        for action, count in action_counts.items():
            distribution[action] = (count / total_actions * 100) if total_actions > 0 else 0.0
        
        return distribution
    
    def calculate_accuracy_by_type(self, predictions: torch.Tensor, targets: torch.Tensor) -> Dict[str, float]:
        """Calculate accuracy separately for move and switch actions."""
        correct_moves = 0
        total_moves = 0
        correct_switches = 0
        total_switches = 0
        
        pred_classes = torch.argmax(predictions, dim=1)
        
        for pred, target in zip(pred_classes, targets):
            pred_val = pred.item()
            target_val = target.item()
            
            if 0 <= target_val < 4:  # Move actions
                total_moves += 1
                if pred_val == target_val:
                    correct_moves += 1
            elif 4 <= target_val < 9:  # Switch actions
                total_switches += 1
                if pred_val == target_val:
                    correct_switches += 1
        
        move_acc = (correct_moves / total_moves * 100) if total_moves > 0 else 0.0
        switch_acc = (correct_switches / total_switches * 100) if total_switches > 0 else 0.0
        
        return {
            'move_accuracy': move_acc,
            'switch_accuracy': switch_acc,
            'move_count': total_moves,
            'switch_count': total_switches
        }
    
    def train_epoch(self, dataloader: DataLoader) -> Dict[str, float]:
        """Train for one epoch with enhanced metrics."""
        self.model.train()
        self.state_processor.train()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_predictions = []
        all_targets = []
        
        for batch_idx, batch in enumerate(dataloader):
            try:
                # Get batch data
                states = batch['state']  # Should be processed state tensors
                action_indices = batch['action_indices'].to(self.device)
                
                # Ensure states are on device
                if isinstance(states, torch.Tensor):
                    states = states.to(self.device)
                elif isinstance(states, dict):
                    states = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in states.items()}
                
                # Forward pass
                if isinstance(states, torch.Tensor):
                    # States are already processed tensors
                    model_input = states
                else:
                    # Process raw states through state processor
                    model_input = self.state_processor(states)
                
                # Get model predictions
                predictions = self.model(model_input)
                
                # Calculate loss
                loss = self.criterion(predictions, action_indices)
                
                # Backward pass
                self.optimizer.zero_grad()
                loss.backward()
                self.optimizer.step()
                
                # Track metrics
                total_loss += loss.item()
                
                # Accuracy calculation
                pred_classes = torch.argmax(predictions, dim=1)
                correct = (pred_classes == action_indices).sum().item()
                total_correct += correct
                total_samples += action_indices.size(0)
                
                # Store for detailed analysis
                all_predictions.append(predictions.detach().cpu())
                all_targets.append(action_indices.detach().cpu())
                
                if batch_idx % 100 == 0:
                    logger.info(f"Batch {batch_idx}, Loss: {loss.item():.4f}, Acc: {correct/action_indices.size(0)*100:.2f}%")
                    
            except Exception as e:
                logger.error(f"Error in training batch {batch_idx}: {e}")
                continue
        
        # Calculate epoch metrics
        avg_loss = total_loss / len(dataloader)
        avg_accuracy = (total_correct / total_samples * 100) if total_samples > 0 else 0.0
        
        # Calculate type-specific accuracies
        if all_predictions and all_targets:
            all_preds = torch.cat(all_predictions, dim=0)
            all_targs = torch.cat(all_targets, dim=0)
            type_accuracies = self.calculate_accuracy_by_type(all_preds, all_targs)
        else:
            type_accuracies = {'move_accuracy': 0.0, 'switch_accuracy': 0.0, 'move_count': 0, 'switch_count': 0}
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            **type_accuracies
        }
    
    def validate(self, dataloader: DataLoader) -> Dict[str, float]:
        """Validate the model with enhanced metrics."""
        self.model.eval()
        self.state_processor.eval()
        
        total_loss = 0.0
        total_correct = 0
        total_samples = 0
        all_predictions = []
        all_targets = []
        
        with torch.no_grad():
            for batch in dataloader:
                try:
                    # Get batch data
                    states = batch['state']
                    action_indices = batch['action_indices'].to(self.device)
                    
                    # Ensure states are on device
                    if isinstance(states, torch.Tensor):
                        states = states.to(self.device)
                    elif isinstance(states, dict):
                        states = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in states.items()}
                    
                    # Forward pass
                    if isinstance(states, torch.Tensor):
                        model_input = states
                    else:
                        model_input = self.state_processor(states)
                    
                    predictions = self.model(model_input)
                    loss = self.criterion(predictions, action_indices)
                    
                    # Track metrics
                    total_loss += loss.item()
                    
                    pred_classes = torch.argmax(predictions, dim=1)
                    correct = (pred_classes == action_indices).sum().item()
                    total_correct += correct
                    total_samples += action_indices.size(0)
                    
                    # Store for detailed analysis
                    all_predictions.append(predictions.cpu())
                    all_targets.append(action_indices.cpu())
                    
                except Exception as e:
                    logger.error(f"Error in validation batch: {e}")
                    continue
        
        # Calculate metrics
        avg_loss = total_loss / len(dataloader)
        avg_accuracy = (total_correct / total_samples * 100) if total_samples > 0 else 0.0
        
        # Calculate type-specific accuracies
        if all_predictions and all_targets:
            all_preds = torch.cat(all_predictions, dim=0)
            all_targs = torch.cat(all_targets, dim=0)
            type_accuracies = self.calculate_accuracy_by_type(all_preds, all_targs)
        else:
            type_accuracies = {'move_accuracy': 0.0, 'switch_accuracy': 0.0, 'move_count': 0, 'switch_count': 0}
        
        return {
            'loss': avg_loss,
            'accuracy': avg_accuracy,
            **type_accuracies
        }
    
    def train(
        self,
        train_dataloader: DataLoader,
        val_dataloader: DataLoader,
        num_epochs: int,
        save_dir: Path,
        save_every: int = 5
    ):
        """Train the model with enhanced logging and checkpointing."""
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
        
        logger.info("Starting enhanced behavioral cloning training...")
        logger.info(f"Device: {self.device}")
        logger.info(f"Class weights: {self.class_weights}")
        
        # Calculate initial action distribution
        logger.info("Calculating action distribution in training data...")
        train_distribution = self.calculate_action_distribution(train_dataloader)
        val_distribution = self.calculate_action_distribution(val_dataloader)
        
        logger.info("Training action distribution:")
        for action, pct in train_distribution.items():
            logger.info(f"  {action}: {pct:.2f}%")
        
        best_val_accuracy = 0.0
        best_switch_accuracy = 0.0
        
        for epoch in range(num_epochs):
            logger.info(f"\nEpoch {epoch + 1}/{num_epochs}")
            
            # Training
            train_metrics = self.train_epoch(train_dataloader)
            
            # Validation
            val_metrics = self.validate(val_dataloader)
            
            # Log metrics
            logger.info(f"Train - Loss: {train_metrics['loss']:.4f}, "
                       f"Acc: {train_metrics['accuracy']:.2f}%, "
                       f"Move Acc: {train_metrics['move_accuracy']:.2f}%, "
                       f"Switch Acc: {train_metrics['switch_accuracy']:.2f}%")
            
            logger.info(f"Val   - Loss: {val_metrics['loss']:.4f}, "
                       f"Acc: {val_metrics['accuracy']:.2f}%, "
                       f"Move Acc: {val_metrics['move_accuracy']:.2f}%, "
                       f"Switch Acc: {val_metrics['switch_accuracy']:.2f}%")
            
            # Store metrics
            self.metrics['train_loss'].append(train_metrics['loss'])
            self.metrics['val_loss'].append(val_metrics['loss'])
            self.metrics['train_accuracy'].append(train_metrics['accuracy'])
            self.metrics['val_accuracy'].append(val_metrics['accuracy'])
            self.metrics['move_accuracy'].append(val_metrics['move_accuracy'])
            self.metrics['switch_accuracy'].append(val_metrics['switch_accuracy'])
            
            # Save best models
            if val_metrics['accuracy'] > best_val_accuracy:
                best_val_accuracy = val_metrics['accuracy']
                self.save_checkpoint(save_dir / "best_model.pth", epoch, val_metrics)
                logger.info(f"New best overall accuracy: {best_val_accuracy:.2f}%")
            
            if val_metrics['switch_accuracy'] > best_switch_accuracy:
                best_switch_accuracy = val_metrics['switch_accuracy']
                self.save_checkpoint(save_dir / "best_switch_model.pth", epoch, val_metrics)
                logger.info(f"New best switch accuracy: {best_switch_accuracy:.2f}%")
            
            # Regular checkpointing
            if (epoch + 1) % save_every == 0:
                self.save_checkpoint(save_dir / f"checkpoint_epoch_{epoch + 1}.pth", epoch, val_metrics)
            
        # Save final metrics
        self.save_metrics(save_dir / "training_metrics.json")
        logger.info("Training completed!")
    
    def save_checkpoint(self, path: Path, epoch: int, metrics: Dict[str, float]):
        """Save model checkpoint."""
        torch.save({
            'epoch': epoch,
            'model_state_dict': self.model.state_dict(),
            'state_processor_state_dict': self.state_processor.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'metrics': metrics,
            'class_weights': self.class_weights
        }, path)
    
    def save_metrics(self, path: Path):
        """Save training metrics to JSON."""
        with open(path, 'w') as f:
            json.dump(self.metrics, f, indent=2)
    
    def _process_batch_states(self, states: List[Dict[str, Any]]) -> torch.Tensor:
        """
        Process a batch of states through the state processor.
        """
        from .state_converter import StateConverter
        
        # Create converter if not exists
        if not hasattr(self, 'state_converter'):
            self.state_converter = StateConverter(self.state_processor)
        
        # Convert each state dict to tensor format
        batch_tensors = []
        for state_dict in states:
            tensor = self.state_converter.state_to_tensor(state_dict)
            
            # Check for NaN/inf in state tensor and fix if needed
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                logger.warning("Invalid values detected in state tensor, replacing with zeros")
                tensor = torch.zeros_like(tensor)
            
            batch_tensors.append(tensor)
        
        # Stack into batch and create longer sequences for better GPU utilization
        state_tensors = torch.stack(batch_tensors).to(self.device)  # [batch_size, d_model]
        
        # Clamp values to reasonable range to prevent overflow
        state_tensors = torch.clamp(state_tensors, min=-100.0, max=100.0)
        
        # Create sequences of length 8 instead of 1 for better GPU utilization
        # We'll duplicate the state tensor and add positional variation
        seq_len = 8
        batch_size = state_tensors.shape[0]
        
        # Expand to sequence format: [batch_size, seq_len, d_model]
        sequences = state_tensors.unsqueeze(1).expand(batch_size, seq_len, -1).clone()
        
        # Add positional information to distinguish sequence positions
        for i in range(seq_len):
            # Add position encoding as a small offset
            pos_encoding = torch.ones_like(sequences[:, i, :]) * (i * 0.01)
            sequences[:, i, :] += pos_encoding
        
        # Final check for invalid values
        if torch.isnan(sequences).any() or torch.isinf(sequences).any():
            logger.error("NaN/inf detected in final sequences, replacing with random normal")
            sequences = torch.randn_like(sequences) * 0.1
        
        return sequences
    
    def _process_batch_actions(self, actions: List[Dict[str, Any]]) -> torch.Tensor:
        """
        Convert action dictionaries to action indices for training.
        """
        from .state_converter import convert_action_to_indices
        
        # Convert actions to indices
        action_indices = []
        for action in actions:
            if isinstance(action, dict):
                # If it's a raw action dict, convert it
                converted = convert_action_to_indices(action)
                action_indices.append(converted.get('action_type', 0))
            else:
                # If it's already an index, use it directly
                action_indices.append(action)
        
        return torch.tensor(action_indices, dtype=torch.long).to(self.device) 