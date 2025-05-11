import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import Dict, List, Tuple, Optional
from dataclasses import dataclass

from .rl_player import TransformerRLPlayer
from poke_env.environment.abstract_battle import AbstractBattle

@dataclass
class Experience:
    """Represents a single experience in the replay buffer."""
    state: torch.Tensor
    action_logits: Dict[str, torch.Tensor]
    action_indices: Dict[str, int]
    reward: float
    next_state: Optional[torch.Tensor]
    done: bool

class ReplayBuffer:
    """Stores and samples experiences for training."""
    def __init__(self, capacity: int = 10000):
        self.buffer = deque(maxlen=capacity)

    def add(self, experience: Experience):
        """Adds a new experience to the buffer."""
        self.buffer.append(experience)

    def sample(self, batch_size: int) -> List[Experience]:
        """Samples a batch of experiences."""
        return random.sample(self.buffer, min(batch_size, len(self.buffer)))

    def __len__(self) -> int:
        return len(self.buffer)

class PokemonRLTrainer:
    """
    Handles the training loop for the Pokemon RL agent.
    Uses PPO (Proximal Policy Optimization) for stable training.
    """
    def __init__(
        self,
        player: TransformerRLPlayer,
        learning_rate: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_ratio: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        max_grad_norm: float = 0.5,
        device: torch.device = torch.device("cpu")
    ):
        self.player = player
        self.device = device
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_ratio = clip_ratio
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.max_grad_norm = max_grad_norm

        # Initialize optimizer
        self.optimizer = optim.Adam(player.action_model.parameters(), lr=learning_rate)

        # Initialize replay buffer
        self.replay_buffer = ReplayBuffer()

    def compute_gae(
        self,
        rewards: List[float],
        values: List[float],
        next_value: float,
        dones: List[bool]
    ) -> Tuple[List[float], List[float]]:
        """
        Computes Generalized Advantage Estimation (GAE).
        """
        advantages = []
        returns = []
        gae = 0
        next_value = next_value

        for reward, value, done in zip(reversed(rewards), reversed(values), reversed(dones)):
            if done:
                next_value = 0
                gae = 0

            delta = reward + self.gamma * next_value - value
            gae = delta + self.gamma * self.gae_lambda * gae
            next_value = value

            advantages.insert(0, gae)
            returns.insert(0, gae + value)

        return advantages, returns

    def update_policy(self, batch_size: int = 64, epochs: int = 10):
        """
        Updates the policy using PPO.
        """
        if len(self.replay_buffer) < batch_size:
            return

        # Sample experiences
        experiences = self.replay_buffer.sample(batch_size)

        # Prepare batch data
        states = torch.stack([exp.state for exp in experiences])
        old_action_logits = {
            k: torch.stack([exp.action_logits[k] for exp in experiences])
            for k in experiences[0].action_logits.keys()
        }
        old_action_indices = {
            k: torch.tensor([exp.action_indices[k] for exp in experiences])
            for k in experiences[0].action_indices.keys()
        }
        rewards = torch.tensor([exp.reward for exp in experiences], device=self.device)
        dones = torch.tensor([exp.done for exp in experiences], device=self.device)

        # Compute advantages and returns
        with torch.no_grad():
            # Get value predictions for all states
            values = self.player.action_model.get_value(states)
            next_values = torch.cat([values[1:], torch.tensor([0.0], device=self.device)])
            
            # Compute GAE
            advantages, returns = self.compute_gae(
                rewards.tolist(),
                values.tolist(),
                next_values[-1].item(),
                dones.tolist()
            )
            advantages = torch.tensor(advantages, device=self.device)
            returns = torch.tensor(returns, device=self.device)

            # Normalize advantages
            advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        # PPO update
        for _ in range(epochs):
            # Get new action logits and values
            new_action_logits = self.player.action_model(states)
            new_values = self.player.action_model.get_value(states)

            # Compute action probabilities
            old_probs = {
                k: F.softmax(logits, dim=-1).gather(1, indices.unsqueeze(1))
                for k, (logits, indices) in zip(old_action_logits.keys(), zip(old_action_logits.values(), old_action_indices.values()))
            }
            new_probs = {
                k: F.softmax(logits, dim=-1).gather(1, indices.unsqueeze(1))
                for k, (logits, indices) in zip(new_action_logits.keys(), zip(new_action_logits.values(), old_action_indices.values()))
            }

            # Compute probability ratios
            ratios = {
                k: new_prob / (old_prob + 1e-8)
                for k, (new_prob, old_prob) in zip(new_probs.keys(), zip(new_probs.values(), old_probs.values()))
            }

            # Compute PPO loss
            policy_losses = []
            for ratio in ratios.values():
                # Clipped surrogate loss
                surr1 = ratio * advantages.unsqueeze(1)
                surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages.unsqueeze(1)
                policy_losses.append(-torch.min(surr1, surr2).mean())

            # Value loss
            value_loss = F.mse_loss(new_values, returns)

            # Entropy bonus
            entropy = sum(
                -torch.sum(F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1), dim=-1).mean()
                for logits in new_action_logits.values()
            )

            # Total loss
            loss = (
                sum(policy_losses) +
                self.value_coef * value_loss -
                self.entropy_coef * entropy
            )

            # Optimize
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.player.action_model.parameters(), self.max_grad_norm)
            self.optimizer.step()

    def train_episode(self, battle: AbstractBattle) -> float:
        """
        Trains the agent for one episode.
        Returns the total reward for the episode.
        """
        self.player.reset()
        total_reward = 0.0
        done = False

        while not done:
            # Choose action
            battle_order = self.player.choose_move(battle)
            
            # Store experience
            experience = Experience(
                state=self.player._current_battle_state_tensor,
                action_logits=self.player._last_action_logits,
                action_indices=self.player._last_action_indices,
                reward=self.player._current_turn_reward,
                next_state=None,  # Will be updated after battle update
                done=False
            )

            # Execute action and get new state
            # Note: In poke-env, this is handled by the environment
            # We just need to wait for the next turn

            # Update rewards
            self.player._update_rewards(battle)
            total_reward += self.player._current_turn_reward

            # Check if episode is done
            done = battle.finished

            # Update experience with next state and done flag
            experience.next_state = self.player._current_battle_state_tensor
            experience.done = done

            # Add to replay buffer
            self.replay_buffer.add(experience)

            # Update policy
            self.update_policy()

        return total_reward

    def save_checkpoint(self, path: str):
        """Saves the current model and optimizer state."""
        checkpoint = {
            'model_state_dict': self.player.action_model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
        }
        torch.save(checkpoint, path)

    def load_checkpoint(self, path: str):
        """Loads a saved checkpoint."""
        checkpoint = torch.load(path, map_location=self.device)
        self.player.action_model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict']) 