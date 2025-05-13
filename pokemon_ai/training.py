# pokemon_ai/training.py
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
import numpy as np
import logging
from collections import deque # Keep deque if needed for other things, but not for main buffer
import random
from typing import Dict, List, Tuple, Optional, Any
from dataclasses import dataclass, field

from .rl_player import TransformerRLPlayer # Assuming relative import is correct
from poke_env.environment.abstract_battle import AbstractBattle

logger = logging.getLogger(__name__)

@dataclass
class TrajectoryData:
    """Holds processed data for a single trajectory/rollout segment."""
    states: List[torch.Tensor] = field(default_factory=list)
    action_logits: List[Dict[str, torch.Tensor]] = field(default_factory=list) # Logits used
    action_indices: List[Dict[str, int]] = field(default_factory=list)       # Actions taken
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    values: List[float] = field(default_factory=list)         # V(s_t) - Calculated during processing
    # Store log probs calculated with the policy *at the time of collection*
    log_probs: List[Dict[str, float]] = field(default_factory=list)

@dataclass
class RolloutBufferStorage:
    """Stores collected trajectory data before processing for PPO update."""
    states: List[torch.Tensor] = field(default_factory=list)
    action_logits: List[Dict[str, torch.Tensor]] = field(default_factory=list)
    action_indices: List[Dict[str, int]] = field(default_factory=list)
    rewards: List[float] = field(default_factory=list)
    dones: List[bool] = field(default_factory=list)
    values: List[float] = field(default_factory=list)
    log_probs: List[Dict[str, float]] = field(default_factory=list)

    # --- Data processed after collection ---
    advantages: Optional[torch.Tensor] = None # Tensor after GAE calculation
    returns: Optional[torch.Tensor] = None    # Tensor after GAE calculation

    def add_trajectory(self, trajectory: TrajectoryData):
        """Appends data from a processed trajectory."""
        self.states.extend(trajectory.states)
        self.action_logits.extend(trajectory.action_logits)
        self.action_indices.extend(trajectory.action_indices)
        self.rewards.extend(trajectory.rewards)
        self.dones.extend(trajectory.dones)
        self.values.extend(trajectory.values)
        self.log_probs.extend(trajectory.log_probs) # Add log_probs

    def compute_advantages_and_returns(self, last_value: float, gamma: float, gae_lambda: float, device: torch.device):
        """Computes GAE and returns for the entire buffer."""
        if not self.rewards:
            logger.warning("Attempted to compute GAE on empty rollout buffer.")
            self.advantages = torch.tensor([], device=device)
            self.returns = torch.tensor([], device=device)
            return

        advantages = []
        gae = 0.0
        # Ensure last_value is a float/scalar tensor
        current_next_value = last_value # V(s_N)

        # Iterate backwards through the collected data
        for i in reversed(range(len(self.rewards))):
            reward = self.rewards[i]
            value = self.values[i]
            done = self.dones[i]
            mask = 1.0 - float(done)

            delta = reward + gamma * current_next_value * mask - value
            gae = delta + gamma * gae_lambda * mask * gae
            current_return = gae + value

            advantages.insert(0, gae)
            # Update the 'next_value' for the previous step
            current_next_value = value

        self.advantages = torch.tensor(advantages, dtype=torch.float32, device=device)
        # Returns are Advantage + Value(s_t)
        self.returns = self.advantages + torch.tensor(self.values, dtype=torch.float32, device=device)

        # Normalize advantages (optional but common)
        self.advantages = (self.advantages - self.advantages.mean()) / (self.advantages.std() + 1e-8)

    def generate_batches(self, batch_size: int, num_epochs: int) -> Dict[str, Any]:
        """Generator yielding mini-batches for PPO updates."""
        if self.advantages is None or self.returns is None or not self.states:
            logger.error("Cannot generate batches: Advantages/Returns not computed or buffer is empty.")
            return # Or raise error

        num_samples = len(self.states)
        indices = np.arange(num_samples)

        # Combine action logits and log_probs for easier batching
        # Assuming keys are consistent across the list
        action_keys = self.action_logits[0].keys()
        all_old_logits = {k: torch.stack([log[k] for log in self.action_logits]) for k in action_keys}
        all_old_log_probs = {k: torch.tensor([lp[k] for lp in self.log_probs], dtype=torch.float32) for k in action_keys}
        all_actions = {k: torch.tensor([idx[k] for idx in self.action_indices]) for k in action_keys}
        all_states_tensor = torch.stack(self.states) # Stack states into a single tensor

        for _ in range(num_epochs):
            np.random.shuffle(indices)
            for start in range(0, num_samples, batch_size):
                end = start + batch_size
                batch_indices = indices[start:end]

                yield {
                    "states": all_states_tensor[batch_indices].squeeze(1),
                    "old_log_probs": {k: v[batch_indices] for k, v in all_old_log_probs.items()},
                    "actions": {k: v[batch_indices] for k, v in all_actions.items()},
                    "advantages": self.advantages[batch_indices],
                    "returns": self.returns[batch_indices]
                    # Removed old_logits as they are not directly used in the loss calc (only log_probs are)
                }

    def clear(self):
        """Clears all stored data."""
        self.states.clear()
        self.action_logits.clear()
        self.action_indices.clear()
        self.rewards.clear()
        self.dones.clear()
        self.values.clear()
        self.log_probs.clear() # Clear log_probs
        self.advantages = None
        self.returns = None

    def __len__(self):
        return len(self.states)


class PokemonRLTrainer:
    """
    Handles the training loop for the Pokemon RL agent using PPO.
    Collects trajectories, computes GAE, and updates the policy.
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
        # --- PPO Specific Training Params ---
        n_steps: int = 2048, # Number of steps to collect before update
        batch_size: int = 64, # Minibatch size for update epochs
        n_epochs: int = 10, # Number of epochs per update cycle
        win_bonus: float = 10.0,
        loss_penalty: float = -10.0,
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
        self.n_steps = n_steps # Target steps per rollout collection
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.win_bonus = win_bonus
        self.loss_penalty = loss_penalty

        self.optimizer = optim.Adam(player.action_model.parameters(), lr=learning_rate)
        # Use the new RolloutBufferStorage
        self.rollout_buffer = RolloutBufferStorage()

        self._last_value_estimate = 0.0 # To store V(s_N) for GAE calc

        logger.info("PokemonRLTrainer (PPO with Rollout Buffer) initialized.")

    def set_last_value_estimate(self, value: float):
        """Stores the estimated value of the very last state encountered in the rollout."""
        self._last_value_estimate = value


    def process_battle_experience(self, battle: AbstractBattle) -> Optional[TrajectoryData]:
        """
        Processes a completed battle's history into a TrajectoryData object.
        Calculates per-step rewards and fetches stored values & log probs.

        Args:
            battle: The completed AbstractBattle object.

        Returns:
            A TrajectoryData object for the battle, or None if processing fails.
        """
        battle_tag = battle.battle_tag
        logger.info(f"Processing battle {battle_tag} history for trajectory.")

        battle_history = self.player.battle_data.get(battle_tag)

        logger.info(battle_history.keys())
        if not battle_history or 'turns' not in battle_history or not battle_history['turns']:
            logger.warning(f"No turn data found for {battle_tag}. Cannot create trajectory.")
            # self.player.battle_data.pop(battle_tag, None)
            return None

        turns_data = battle_history['turns']
        try:
            sorted_turns = sorted(turns_data.keys())
        except TypeError:
            logger.error(f"Turn keys for {battle_tag} not sortable. Data: {turns_data.keys()}")
            # self.player.battle_data.pop(battle_tag, None)
            return None

        if not sorted_turns:
            logger.warning(f"Turn data for {battle_tag} empty. Skipping trajectory.")
            # self.player.battle_data.pop(battle_tag, None)
            return None

        trajectory = TrajectoryData()
        total_reward_calculated = 0.0

        for i, turn_num in enumerate(sorted_turns):
            current_turn_data = turns_data.get(turn_num)
            # logger.info(f"current_turn_data: {current_turn_data}")
            if not current_turn_data or \
               'state_tensor' not in current_turn_data or \
               'action_logits' not in current_turn_data or \
               'action_indices' not in current_turn_data or \
               'state_value' not in current_turn_data or \
               'action_log_probs' not in current_turn_data: # Check for log_probs too
                logger.warning(f"Incomplete data for turn {turn_num} in {battle_tag}. Skipping turn.")
                continue

            state_t = current_turn_data['state_tensor']
            logits_t = current_turn_data['action_logits']
            indices_t = current_turn_data['action_indices']
            value_t = current_turn_data['state_value']
            log_probs_t = current_turn_data['action_log_probs'] # Get stored log_probs

            is_last_turn = (i == len(sorted_turns) - 1)
            done_t = is_last_turn

            next_value_t_plus_1 = 0.0 # Default value for terminal next state
            if not is_last_turn:
                next_turn_num = sorted_turns[i+1]
                next_turn_data = turns_data.get(next_turn_num)
                if next_turn_data and 'state_value' in next_turn_data:
                    next_value_t_plus_1 = next_turn_data['state_value']
                else:
                    logger.error(f"Missing state_value for next turn {next_turn_num} in {battle_tag}. Assuming terminal.")
                    done_t = True
                    next_value_t_plus_1 = 0.0

            # --- Reward Calculation ---
            # Simple immediate reward (e.g., +1 win, -1 loss, 0 otherwise)
            # OR a shaping reward based on value difference (careful with stability)
            # Let's use a simple immediate reward for now, applied ONLY at the end
            reward_t = 0.0
            if done_t:
                if battle.won:
                    reward_t = self.win_bonus # Using win_bonus directly as reward
                elif battle.lost:
                    reward_t = self.loss_penalty # Using loss_penalty directly as reward
                # Potentially add small reward/penalty per step otherwise? (-0.01?)

            total_reward_calculated += reward_t # Keep track for logging if needed

            # --- Store in Trajectory ---
            # Apply squeeze IF states/logits were stored as [1, ...]
            # Assuming they are now stored squeezed based on previous discussion
            trajectory.states.append(state_t.detach().cpu())
            trajectory.action_logits.append({k: v.detach().cpu() for k, v in logits_t.items()})
            trajectory.action_indices.append(indices_t)
            trajectory.rewards.append(reward_t)
            trajectory.dones.append(done_t)
            trajectory.values.append(value_t) # Store V(s_t)
            trajectory.log_probs.append(log_probs_t) # Store log P(a_t | s_t)

        # --- Cleanup ---
        # self.player.battle_data.pop(battle_tag, None)
        logger.debug(f"Processed battle {battle_tag} into trajectory. Length: {len(trajectory.states)}. Total Reward: {total_reward_calculated:.2f}")

        return trajectory


    def collect_rollouts(self, battle: AbstractBattle):
        """Processes a finished battle and adds its trajectory to the buffer."""
        trajectory = self.process_battle_experience(battle)
        if trajectory:
            self.rollout_buffer.add_trajectory(trajectory)
            logger.info(f"Added trajectory from battle {battle.battle_tag}. Buffer size: {len(self.rollout_buffer)} steps.")

        # Check if buffer is full enough to trigger update
        # We also need the value of the very last state encountered *after* the rollout ends
        # This needs to be handled carefully in the main loop (train.py)
        # The main loop should call model.get_value() on the state encountered *after* the
        # rollout collection finishes and pass it via set_last_value_estimate.
        # For simplicity here, we might assume 0 if the last step was 'done'.

        # This function now primarily adds data. The decision to update is external.

    def should_update(self) -> bool:
        """Checks if enough steps have been collected."""
        return len(self.rollout_buffer) >= self.n_steps

    def update_policy(self):
        """
        Updates the policy using PPO with data accumulated in the rollout buffer.
        Assumes GAE/returns have been computed externally or are computed here.
        """
        if not self.should_update():
            logger.warning("Update called but not enough steps collected.")
            return

        logger.info(f"Starting PPO update. Buffer size: {len(self.rollout_buffer)} steps.")

        # --- Compute Advantages and Returns ---
        # Requires the value estimate of the state *after* the last collected step.
        # This needs coordination with the main loop. For now, assume last step was terminal (value 0)
        # OR use the stored value of the last state if not terminal (less accurate).
        # A better approach: train.py gets the value of the state *immediately following*
        # the collection phase and passes it here.
        # Placeholder: Use value of last state if not done, else 0.
        if not self.rollout_buffer.dones[-1]:
             last_value = self.rollout_buffer.values[-1] # Approx V(s_N)
             logger.warning(f"Rollout ended mid-episode. Using last state value {last_value:.4f} for GAE bootstrapping.")
        else:
             last_value = 0.0 # Terminal state has value 0

        # Compute GAE for the whole buffer
        self.rollout_buffer.compute_advantages_and_returns(last_value, self.gamma, self.gae_lambda, self.device)

        logger.info(f"GAE & Returns computed. Starting {self.n_epochs} PPO epochs with batch size {self.batch_size}.")

        # --- PPO Update Loop ---
        self.player.set_train_mode(True) # Ensure model is in training mode

        for epoch, batch in enumerate(self.rollout_buffer.generate_batches(self.batch_size, self.n_epochs)):
            
            states = batch["states"].to(self.device)
            logger.info(f"states.shape: {states.shape}")
            old_log_probs_batch = {k: v.to(self.device) for k, v in batch["old_log_probs"].items()}
            actions_batch = {k: v.to(self.device) for k, v in batch["actions"].items()}
            advantages_batch = batch["advantages"].to(self.device)
            returns_batch = batch["returns"].to(self.device)

            # Get new action logits, log_probs, values, and entropy from the current policy
            new_action_logits_dict = self.player.action_model(states)
            new_values = self.player.action_model.get_value(states).squeeze(-1)

            total_policy_loss = 0
            total_entropy = 0
            num_action_heads = len(actions_batch.keys())

            # Calculate loss components for each action head
            for k in actions_batch.keys():
                # Log prob of actions taken according to NEW policy
                dist = torch.distributions.Categorical(logits=new_action_logits_dict[k])
                new_log_probs = dist.log_prob(actions_batch[k])
                entropy = dist.entropy().mean()

                # Ratio r_t(theta) = exp(log P_new - log P_old)
                # Ensure old_log_probs are detached (should be from buffer)
                ratio = torch.exp(new_log_probs - old_log_probs_batch[k].detach())

                # Clipped Surrogate Objective
                surr1 = ratio * advantages_batch
                surr2 = torch.clamp(ratio, 1.0 - self.clip_ratio, 1.0 + self.clip_ratio) * advantages_batch
                policy_loss = -torch.min(surr1, surr2).mean()

                total_policy_loss += policy_loss
                total_entropy += entropy

            # Value Function Loss
            # Clip value loss (optional, PPO2 feature)
            # values_pred_clipped = old_values_batch + torch.clamp(new_values - old_values_batch, -self.clip_ratio, self.clip_ratio)
            # value_loss_unclipped = F.mse_loss(new_values, returns_batch)
            # value_loss_clipped = F.mse_loss(values_pred_clipped, returns_batch)
            # value_loss = 0.5 * torch.max(value_loss_unclipped, value_loss_clipped)
            # --- Simpler MSE value loss ---
            value_loss = F.mse_loss(new_values, returns_batch)

            # Total Loss
            loss = (
                (total_policy_loss / num_action_heads) +
                self.value_coef * value_loss -
                self.entropy_coef * (total_entropy / num_action_heads)
            )

            # Optimization Step
            self.optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.player.action_model.parameters(), self.max_grad_norm)
            self.optimizer.step()

            # logger.debug(f"Epoch {epoch // (len(self.rollout_buffer)//self.batch_size)}, Batch {epoch % (len(self.rollout_buffer)//self.batch_size)}, Loss: {loss.item():.4f}") # Adjust logging if needed

        self.player.set_train_mode(False) # Set back to eval

        # Clear the buffer after updates are done
        self.rollout_buffer.clear()
        logger.info("PPO update finished. Rollout buffer cleared.")


    # --- Checkpoint Saving/Loading (Keep as is) ---
    def save_checkpoint(self, path: str):
        """Saves the current model and optimizer state."""
        try:
            checkpoint = {
                'model_state_dict': self.player.action_model.state_dict(),
                'optimizer_state_dict': self.optimizer.state_dict(),
            }
            torch.save(checkpoint, path)
            logger.info(f"Checkpoint saved successfully to {path}")
        except Exception as e:
            logger.exception(f"Error saving checkpoint to {path}: {e}")


    def load_checkpoint(self, path: str):
        """Loads a saved checkpoint."""
        try:
            checkpoint = torch.load(path, map_location=self.device)
            self.player.action_model.load_state_dict(checkpoint['model_state_dict'])
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.player.action_model.to(self.device) # Ensure model is on correct device
            # It's good practice to reset optimizer state if loading a checkpoint for fine-tuning
            # or resuming training in a potentially different environment.
            # For simply loading a trained model, loading optimizer state is fine.
            logger.info(f"Checkpoint loaded successfully from {path}")
        except FileNotFoundError:
             logger.error(f"Checkpoint file not found at {path}. Model and optimizer not loaded.")
        except Exception as e:
            logger.exception(f"Error loading checkpoint from {path}: {e}")


# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# import torch.optim as optim
# import numpy as np
# from collections import deque
# import random
# from typing import Dict, List, Tuple, Optional
# from dataclasses import dataclass

# from .rl_player import TransformerRLPlayer
# from poke_env.environment.abstract_battle import AbstractBattle

# @dataclass
# class Experience:
#     """Represents a single experience in the replay buffer."""
#     state: torch.Tensor
#     action_logits: Dict[str, torch.Tensor]
#     action_indices: Dict[str, int]
#     reward: float
#     next_state: Optional[torch.Tensor]
#     done: bool

# class ReplayBuffer:
#     """Stores and samples experiences for training."""
#     def __init__(self, capacity: int = 10000):
#         self.buffer = deque(maxlen=capacity)

#     def add(self, experience: Experience):
#         """Adds a new experience to the buffer."""
#         self.buffer.append(experience)

#     def sample(self, batch_size: int) -> List[Experience]:
#         """Samples a batch of experiences."""
#         return random.sample(self.buffer, min(batch_size, len(self.buffer)))

#     def __len__(self) -> int:
#         return len(self.buffer)

# class PokemonRLTrainer:
#     """
#     Handles the training loop for the Pokemon RL agent.
#     Uses PPO (Proximal Policy Optimization) for stable training.
#     """
#     def __init__(
#         self,
#         player: TransformerRLPlayer,
#         learning_rate: float = 3e-4,
#         gamma: float = 0.99,
#         gae_lambda: float = 0.95,
#         clip_ratio: float = 0.2,
#         value_coef: float = 0.5,
#         entropy_coef: float = 0.01,
#         max_grad_norm: float = 0.5,
#         device: torch.device = torch.device("cpu")
#     ):
#         self.player = player
#         self.device = device
#         self.gamma = gamma
#         self.gae_lambda = gae_lambda
#         self.clip_ratio = clip_ratio
#         self.value_coef = value_coef
#         self.entropy_coef = entropy_coef
#         self.max_grad_norm = max_grad_norm

#         # Initialize optimizer
#         self.optimizer = optim.Adam(player.action_model.parameters(), lr=learning_rate)

#         # Initialize replay buffer
#         self.replay_buffer = ReplayBuffer()

#     def compute_gae(
#         self,
#         rewards: List[float],
#         values: List[float],
#         next_value: float,
#         dones: List[bool]
#     ) -> Tuple[List[float], List[float]]:
#         """
#         Computes Generalized Advantage Estimation (GAE).
#         """
#         advantages = []
#         returns = []
#         gae = 0
#         next_value = next_value

#         for reward, value, done in zip(reversed(rewards), reversed(values), reversed(dones)):
#             if done:
#                 next_value = 0
#                 gae = 0

#             delta = reward + self.gamma * next_value - value
#             gae = delta + self.gamma * self.gae_lambda * gae
#             next_value = value

#             advantages.insert(0, gae)
#             returns.insert(0, gae + value)

#         return advantages, returns

#     def update_policy(self, batch_size: int = 64, epochs: int = 10):
#         """
#         Updates the policy using PPO.
#         """
#         if len(self.replay_buffer) < batch_size:
#             return

#         # Sample experiences
#         experiences = self.replay_buffer.sample(batch_size)

#         # Prepare batch data
#         states = torch.stack([exp.state for exp in experiences])
#         old_action_logits = {
#             k: torch.stack([exp.action_logits[k] for exp in experiences])
#             for k in experiences[0].action_logits.keys()
#         }
#         old_action_indices = {
#             k: torch.tensor([exp.action_indices[k] for exp in experiences])
#             for k in experiences[0].action_indices.keys()
#         }
#         rewards = torch.tensor([exp.reward for exp in experiences], device=self.device)
#         dones = torch.tensor([exp.done for exp in experiences], device=self.device)

#         # Compute advantages and returns
#         with torch.no_grad():
#             # Get value predictions for all states
#             values = self.player.action_model.get_value(states)
#             next_values = torch.cat([values[1:], torch.tensor([0.0], device=self.device)])
            
#             # Compute GAE
#             advantages, returns = self.compute_gae(
#                 rewards.tolist(),
#                 values.tolist(),
#                 next_values[-1].item(),
#                 dones.tolist()
#             )
#             advantages = torch.tensor(advantages, device=self.device)
#             returns = torch.tensor(returns, device=self.device)

#             # Normalize advantages
#             advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

#         # PPO update
#         for _ in range(epochs):
#             # Get new action logits and values
#             new_action_logits = self.player.action_model(states)
#             new_values = self.player.action_model.get_value(states)

#             # Compute action probabilities
#             old_probs = {
#                 k: F.softmax(logits, dim=-1).gather(1, indices.unsqueeze(1))
#                 for k, (logits, indices) in zip(old_action_logits.keys(), zip(old_action_logits.values(), old_action_indices.values()))
#             }
#             new_probs = {
#                 k: F.softmax(logits, dim=-1).gather(1, indices.unsqueeze(1))
#                 for k, (logits, indices) in zip(new_action_logits.keys(), zip(new_action_logits.values(), old_action_indices.values()))
#             }

#             # Compute probability ratios
#             ratios = {
#                 k: new_prob / (old_prob + 1e-8)
#                 for k, (new_prob, old_prob) in zip(new_probs.keys(), zip(new_probs.values(), old_probs.values()))
#             }

#             # Compute PPO loss
#             policy_losses = []
#             for ratio in ratios.values():
#                 # Clipped surrogate loss
#                 surr1 = ratio * advantages.unsqueeze(1)
#                 surr2 = torch.clamp(ratio, 1 - self.clip_ratio, 1 + self.clip_ratio) * advantages.unsqueeze(1)
#                 policy_losses.append(-torch.min(surr1, surr2).mean())

#             # Value loss
#             value_loss = F.mse_loss(new_values, returns)

#             # Entropy bonus
#             entropy = sum(
#                 -torch.sum(F.softmax(logits, dim=-1) * F.log_softmax(logits, dim=-1), dim=-1).mean()
#                 for logits in new_action_logits.values()
#             )

#             # Total loss
#             loss = (
#                 sum(policy_losses) +
#                 self.value_coef * value_loss -
#                 self.entropy_coef * entropy
#             )

#             # Optimize
#             self.optimizer.zero_grad()
#             loss.backward()
#             torch.nn.utils.clip_grad_norm_(self.player.action_model.parameters(), self.max_grad_norm)
#             self.optimizer.step()

#     # def train_episode(self, battle: AbstractBattle) -> float:
#     #     """
#     #     Trains the agent for one episode.
#     #     Returns the total reward for the episode.
#     #     """
#     #     self.player.reset()
#     #     total_reward = 0.0
#     #     done = False

#     #     while not done:
#     #         # Choose action
#     #         battle_order = self.player.choose_move(battle)
            
#     #         # Store experience
#     #         experience = Experience(
#     #             state=self.player._current_battle_state_tensor,
#     #             action_logits=self.player._last_action_logits,
#     #             action_indices=self.player._last_action_indices,
#     #             reward=self.player._current_turn_reward,
#     #             next_state=None,  # Will be updated after battle update
#     #             done=False
#     #         )

#     #         # Execute action and get new state
#     #         # Note: In poke-env, this is handled by the environment
#     #         # We just need to wait for the next turn

#     #         # Update rewards
#     #         self.player._update_rewards(battle)
#     #         total_reward += self.player._current_turn_reward

#     #         # Check if episode is done
#     #         done = battle.finished

#     #         # Update experience with next state and done flag
#     #         experience.next_state = self.player._current_battle_state_tensor
#     #         experience.done = done

#     #         # Add to replay buffer
#     #         self.replay_buffer.add(experience)

#     #         # Update policy
#     #         self.update_policy()

#     #     return total_reward

#     def save_checkpoint(self, path: str):
#         """Saves the current model and optimizer state."""
#         checkpoint = {
#             'model_state_dict': self.player.action_model.state_dict(),
#             'optimizer_state_dict': self.optimizer.state_dict(),
#         }
#         torch.save(checkpoint, path)

#     def load_checkpoint(self, path: str):
#         """Loads a saved checkpoint."""
#         checkpoint = torch.load(path, map_location=self.device)
#         self.player.action_model.load_state_dict(checkpoint['model_state_dict'])
#         self.optimizer.load_state_dict(checkpoint['optimizer_state_dict']) 