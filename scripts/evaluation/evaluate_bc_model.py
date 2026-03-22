#!/usr/bin/env python3
"""
Behavioral Cloning Model Evaluation Script

This script evaluates the trained behavioral cloning model by:
1. Loading the best trained model
2. Going through battles step by step
3. Comparing model predictions with actual player actions
4. Providing detailed accuracy metrics and analysis
"""

import os
import sys
import torch
import json
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Any, Optional
from collections import defaultdict, Counter
import argparse
from datetime import datetime

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from data_processing.log_parser.parser import parse_replay_to_perspective_datasets
from data_processing.replay_downloader.utils import get_mongo_collection
from data_processing.behavioral_cloning.state_converter import StateConverter
from data_processing.behavioral_cloning.trainer import BehavioralCloningTrainer
from pokemon_ai.models.transformer import PokemonActionTransformer
from pokemon_ai.processors.input_processor import GameStateInputProcessor
from pokemon_ai.config import settings

class BCModelEvaluator:
    """Evaluates behavioral cloning model performance."""
    
    def __init__(self, model_path: str, device: torch.device):
        """
        Initialize the evaluator.
        
        Args:
            model_path: Path to the trained model checkpoint
            device: Device to run evaluation on
        """
        self.device = device
        self.model_path = model_path
        
        # Initialize components
        self.state_processor = GameStateInputProcessor(
            d_model=settings.D_MODEL,
            max_seq_len=settings.MAX_SEQ_LEN
        ).to(device)
        
        self.model = PokemonActionTransformer(
            d_model=settings.D_MODEL,
            nhead=settings.N_HEAD,
            num_encoder_layers=settings.NUM_ENCODER_LAYERS,
            dim_feedforward=settings.DIM_FEEDFORWARD,
            max_seq_len=settings.MAX_SEQ_LEN,
            num_base_actions=settings.NUM_BASE_ACTIONS,
            num_gimmick_choices=settings.NUM_GIMMICK_CHOICES,
            dropout=settings.DROPOUT
        ).to(device)
        
        self.state_converter = StateConverter(self.state_processor)
        
        # Load vocabularies (recreate the same ones used in training)
        self.vocabularies = self._create_action_vocabularies()
        
        # Load the trained model
        self._load_model()
        
        # Set to evaluation mode
        self.model.eval()
        self.state_processor.eval()
        
    def _create_action_vocabularies(self) -> Dict[str, Dict]:
        """Recreate the action vocabularies used during training."""
        base_actions = [
            'move_1', 'move_2', 'move_3', 'move_4',
            'switch_1', 'switch_2', 'switch_3', 'switch_4', 'switch_5'
        ]
        
        vocabularies = {}
        for perspective in ['p1_perspective', 'p2_perspective']:
            vocab = {action: idx for idx, action in enumerate(base_actions)}
            vocab['<UNK>'] = len(vocab)
            vocabularies[perspective] = vocab
        
        return vocabularies
    
    def _load_model(self):
        """Load the trained model from checkpoint."""
        print(f"Loading model from {self.model_path}")
        
        try:
            checkpoint = torch.load(self.model_path, map_location=self.device)
            
            # Handle different checkpoint formats
            if 'model_state_dict' in checkpoint:
                self.model.load_state_dict(checkpoint['model_state_dict'])
                self.state_processor.load_state_dict(checkpoint['state_processor_state_dict'])
                print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', 'unknown')}")
            else:
                # Assume the checkpoint contains the model state directly
                self.model.load_state_dict(checkpoint)
                print("Loaded model state dict directly")
                
        except Exception as e:
            print(f"Error loading model: {e}")
            raise
    
    def predict_action(self, parsed_state: Dict[str, Any], perspective: str) -> Tuple[str, torch.Tensor, Dict[str, float]]:
        """
        Predict what action the model would take in the given state.
        
        Args:
            parsed_state: Parsed battle state
            perspective: Player perspective ('p1_perspective' or 'p2_perspective')
            
        Returns:
            Tuple of (predicted_action_string, raw_logits, action_probabilities)
        """
        with torch.no_grad():
            try:
                # Convert state to tensor
                state_tensor = self.state_converter.state_to_tensor(parsed_state)
                
                # Ensure tensor is on correct device and has batch dimension
                if state_tensor.dim() == 1:
                    state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension
                state_tensor = state_tensor.to(self.device)
                
                # Get model prediction
                model_output = self.model(state_tensor)
                action_logits = model_output['base_action']  # Shape: [batch_size, num_actions]
                
                # Get probabilities
                action_probs = torch.softmax(action_logits, dim=-1)
                
                # Get predicted action index
                predicted_idx = torch.argmax(action_logits, dim=-1).item()
                
                # Convert index back to action string
                vocab = self.vocabularies[perspective]
                idx_to_action = {idx: action for action, idx in vocab.items()}
                predicted_action = idx_to_action.get(predicted_idx, '<UNK>')
                
                # Create probability distribution dict
                prob_dict = {}
                for action, idx in vocab.items():
                    if idx < action_probs.size(-1):
                        prob_dict[action] = action_probs[0, idx].item()
                    else:
                        prob_dict[action] = 0.0
                
                return predicted_action, action_logits[0], prob_dict
                
            except Exception as e:
                print(f"Error predicting action: {e}")
                # Return default prediction
                return '<UNK>', torch.zeros(len(self.vocabularies[perspective])), {}
    
    def evaluate_battle(self, battle_log: str, battle_id: str = "unknown") -> Dict[str, Any]:
        """
        Evaluate model performance on a single battle.
        
        Args:
            battle_log: Raw battle log string
            battle_id: Battle identifier for logging
            
        Returns:
            Dictionary with evaluation results for this battle
        """
        try:
            # Parse the battle
            perspective_datasets = parse_replay_to_perspective_datasets(battle_log)
            if not perspective_datasets:
                return {"error": "Failed to parse battle"}
            
            results = {
                "battle_id": battle_id,
                "perspectives": {},
                "total_predictions": 0,
                "total_correct": 0
            }
            
            # Evaluate each perspective
            for perspective in ['p1_perspective', 'p2_perspective']:
                if perspective not in perspective_datasets:
                    continue
                    
                state_action_pairs = perspective_datasets[perspective]
                perspective_results = {
                    "predictions": [],
                    "correct": 0,
                    "total": len(state_action_pairs),
                    "accuracy": 0.0,
                    "action_breakdown": defaultdict(lambda: {"correct": 0, "total": 0})
                }
                
                print(f"\nEvaluating {perspective} - {len(state_action_pairs)} decisions")
                
                for i, (state, actual_action) in enumerate(state_action_pairs):
                    try:
                        # Convert actual action to string format
                        actual_action_str = self.state_converter.action_to_string(actual_action, perspective)
                        
                        # Get model prediction
                        predicted_action, logits, probs = self.predict_action(state, perspective)
                        
                        # Check if prediction is correct
                        is_correct = predicted_action == actual_action_str
                        
                        # Record prediction
                        prediction_record = {
                            "turn": i + 1,
                            "actual_action": actual_action_str,
                            "predicted_action": predicted_action,
                            "correct": is_correct,
                            "confidence": max(probs.values()) if probs else 0.0,
                            "top_3_predictions": sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3] if probs else []
                        }
                        
                        perspective_results["predictions"].append(prediction_record)
                        
                        # Update counters
                        if is_correct:
                            perspective_results["correct"] += 1
                        
                        # Update action breakdown
                        perspective_results["action_breakdown"][actual_action_str]["total"] += 1
                        if is_correct:
                            perspective_results["action_breakdown"][actual_action_str]["correct"] += 1
                        
                        # Print progress every 10 decisions
                        if (i + 1) % 10 == 0:
                            current_acc = perspective_results["correct"] / (i + 1)
                            print(f"  Turn {i + 1}: {current_acc:.3f} accuracy")
                            
                    except Exception as e:
                        print(f"Error evaluating turn {i + 1}: {e}")
                        continue
                
                # Calculate final accuracy
                if perspective_results["total"] > 0:
                    perspective_results["accuracy"] = perspective_results["correct"] / perspective_results["total"]
                
                results["perspectives"][perspective] = perspective_results
                results["total_predictions"] += perspective_results["total"]
                results["total_correct"] += perspective_results["correct"]
            
            # Calculate overall accuracy
            if results["total_predictions"] > 0:
                results["overall_accuracy"] = results["total_correct"] / results["total_predictions"]
            else:
                results["overall_accuracy"] = 0.0
            
            return results
            
        except Exception as e:
            print(f"Error evaluating battle {battle_id}: {e}")
            return {"error": str(e), "battle_id": battle_id}
    
    def evaluate_dataset(self, num_battles: int = 50) -> Dict[str, Any]:
        """
        Evaluate model performance on a dataset of battles.
        
        Args:
            num_battles: Number of battles to evaluate
            
        Returns:
            Comprehensive evaluation results
        """
        print(f"=== Evaluating BC Model on {num_battles} battles ===")
        
        # Connect to MongoDB
        collection = get_mongo_collection()
        if collection is None:
            raise RuntimeError("Failed to connect to MongoDB")
        
        # Get battles
        battles = list(collection.find({}).limit(num_battles))
        print(f"Retrieved {len(battles)} battles from database")
        
        # Evaluation results
        all_results = []
        overall_stats = {
            "total_battles": 0,
            "successful_battles": 0,
            "total_predictions": 0,
            "total_correct": 0,
            "perspective_stats": {
                "p1_perspective": {"correct": 0, "total": 0},
                "p2_perspective": {"correct": 0, "total": 0}
            },
            "action_stats": defaultdict(lambda: {"correct": 0, "total": 0}),
            "accuracy_distribution": []
        }
        
        # Evaluate each battle
        for i, battle_doc in enumerate(battles):
            battle_id = str(battle_doc.get('_id', f'battle_{i}'))
            battle_log = battle_doc.get('log', '')
            
            if not battle_log:
                print(f"Skipping battle {battle_id} - no log data")
                continue
            
            print(f"\n--- Battle {i + 1}/{len(battles)}: {battle_id} ---")
            
            # Evaluate this battle
            battle_results = self.evaluate_battle(battle_log, battle_id)
            
            if "error" in battle_results:
                print(f"Error in battle {battle_id}: {battle_results['error']}")
                continue
            
            all_results.append(battle_results)
            
            # Update overall stats
            overall_stats["total_battles"] += 1
            overall_stats["successful_battles"] += 1
            overall_stats["total_predictions"] += battle_results["total_predictions"]
            overall_stats["total_correct"] += battle_results["total_correct"]
            overall_stats["accuracy_distribution"].append(battle_results["overall_accuracy"])
            
            # Update perspective stats
            for perspective, perspective_results in battle_results["perspectives"].items():
                overall_stats["perspective_stats"][perspective]["correct"] += perspective_results["correct"]
                overall_stats["perspective_stats"][perspective]["total"] += perspective_results["total"]
                
                # Update action stats
                for action, action_stats in perspective_results["action_breakdown"].items():
                    overall_stats["action_stats"][action]["correct"] += action_stats["correct"]
                    overall_stats["action_stats"][action]["total"] += action_stats["total"]
            
            # Print running accuracy
            if overall_stats["total_predictions"] > 0:
                running_acc = overall_stats["total_correct"] / overall_stats["total_predictions"]
                print(f"Running accuracy: {running_acc:.3f} ({overall_stats['total_correct']}/{overall_stats['total_predictions']})")
        
        # Calculate final statistics
        final_results = self._calculate_final_stats(overall_stats, all_results)
        
        return final_results
    
    def _calculate_final_stats(self, overall_stats: Dict, all_results: List[Dict]) -> Dict[str, Any]:
        """Calculate final evaluation statistics."""
        
        # Overall accuracy
        if overall_stats["total_predictions"] > 0:
            overall_accuracy = overall_stats["total_correct"] / overall_stats["total_predictions"]
        else:
            overall_accuracy = 0.0
        
        # Perspective accuracies
        perspective_accuracies = {}
        for perspective, stats in overall_stats["perspective_stats"].items():
            if stats["total"] > 0:
                perspective_accuracies[perspective] = stats["correct"] / stats["total"]
            else:
                perspective_accuracies[perspective] = 0.0
        
        # Action accuracies
        action_accuracies = {}
        for action, stats in overall_stats["action_stats"].items():
            if stats["total"] > 0:
                action_accuracies[action] = {
                    "accuracy": stats["correct"] / stats["total"],
                    "count": stats["total"]
                }
        
        # Sort actions by frequency
        action_accuracies = dict(sorted(action_accuracies.items(), 
                                     key=lambda x: x[1]["count"], reverse=True))
        
        # Accuracy distribution stats
        acc_dist = overall_stats["accuracy_distribution"]
        if acc_dist:
            acc_stats = {
                "mean": np.mean(acc_dist),
                "std": np.std(acc_dist),
                "min": np.min(acc_dist),
                "max": np.max(acc_dist),
                "median": np.median(acc_dist)
            }
        else:
            acc_stats = {}
        
        final_results = {
            "evaluation_summary": {
                "model_path": self.model_path,
                "evaluation_date": datetime.now().isoformat(),
                "battles_evaluated": overall_stats["successful_battles"],
                "total_predictions": overall_stats["total_predictions"],
                "overall_accuracy": overall_accuracy
            },
            "perspective_performance": perspective_accuracies,
            "action_performance": action_accuracies,
            "accuracy_statistics": acc_stats,
            "detailed_results": all_results
        }
        
        return final_results

def print_evaluation_summary(results: Dict[str, Any]):
    """Print a formatted summary of evaluation results."""
    
    summary = results["evaluation_summary"]
    print(f"\n{'='*60}")
    print(f"BEHAVIORAL CLONING MODEL EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Model: {summary['model_path']}")
    print(f"Date: {summary['evaluation_date']}")
    print(f"Battles Evaluated: {summary['battles_evaluated']}")
    print(f"Total Predictions: {summary['total_predictions']}")
    print(f"Overall Accuracy: {summary['overall_accuracy']:.3f}")
    
    print(f"\n{'='*40}")
    print(f"PERSPECTIVE PERFORMANCE")
    print(f"{'='*40}")
    for perspective, accuracy in results["perspective_performance"].items():
        print(f"{perspective}: {accuracy:.3f}")
    
    print(f"\n{'='*40}")
    print(f"ACTION PERFORMANCE (Top 10)")
    print(f"{'='*40}")
    action_perf = results["action_performance"]
    for i, (action, stats) in enumerate(list(action_perf.items())[:10]):
        print(f"{action:15} | Accuracy: {stats['accuracy']:.3f} | Count: {stats['count']:4d}")
    
    if "accuracy_statistics" in results and results["accuracy_statistics"]:
        acc_stats = results["accuracy_statistics"]
        print(f"\n{'='*40}")
        print(f"ACCURACY DISTRIBUTION")
        print(f"{'='*40}")
        print(f"Mean:   {acc_stats['mean']:.3f}")
        print(f"Std:    {acc_stats['std']:.3f}")
        print(f"Min:    {acc_stats['min']:.3f}")
        print(f"Max:    {acc_stats['max']:.3f}")
        print(f"Median: {acc_stats['median']:.3f}")

def main():
    """Main evaluation function."""
    parser = argparse.ArgumentParser(description="Evaluate Behavioral Cloning Model")
    parser.add_argument("--model_path", type=str, 
                       default="checkpoints/behavioral_cloning/best_bc_model.pt",
                       help="Path to the trained model checkpoint")
    parser.add_argument("--num_battles", type=int, default=50,
                       help="Number of battles to evaluate on")
    parser.add_argument("--output_file", type=str, default=None,
                       help="File to save detailed results (JSON)")
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Check if model exists
    if not Path(args.model_path).exists():
        print(f"Error: Model file not found at {args.model_path}")
        print("Available models:")
        checkpoint_dir = Path("checkpoints/behavioral_cloning")
        if checkpoint_dir.exists():
            for model_file in checkpoint_dir.glob("*.pt"):
                print(f"  {model_file}")
        return
    
    try:
        # Initialize evaluator
        evaluator = BCModelEvaluator(args.model_path, device)
        
        # Run evaluation
        results = evaluator.evaluate_dataset(args.num_battles)
        
        # Print summary
        print_evaluation_summary(results)
        
        # Save detailed results if requested
        if args.output_file:
            with open(args.output_file, 'w') as f:
                json.dump(results, f, indent=2, default=str)
            print(f"\nDetailed results saved to {args.output_file}")
        
    except Exception as e:
        print(f"Error during evaluation: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()