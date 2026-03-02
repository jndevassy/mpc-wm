"""MPC planner for closed-loop control."""

from typing import Optional, Tuple
import torch
import numpy as np

from ..dynamics import DynamicsHead
from ..memory import EpisodicMemory
from .cost import goal_cost, memory_cost


class MPCPlanner:
    """
    Model Predictive Control planner.
    
    Samples action sequences, rolls out dynamics, and selects best action.
    """
    
    def __init__(
        self,
        dynamics_model: DynamicsHead,
        horizon: int = 5,
        num_samples: int = 100,
        device: str = "cuda",
    ):
        """
        Initialize MPC planner.
        
        Args:
            dynamics_model: Trained dynamics head
            horizon: Planning horizon H
            num_samples: Number of action sequences to sample
            device: Device for computation
        """
        self.dynamics_model = dynamics_model
        self.horizon = horizon
        self.num_samples = num_samples
        self.device = device
        self.num_actions = dynamics_model.action_embedding.num_embeddings
    
    def plan(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        memory_bank: Optional[EpisodicMemory] = None,
        alpha: float = 1.0,
        beta: float = 1.0,
        memory_mode: str = "combined",
    ) -> Tuple[torch.Tensor, dict]:
        """
        Plan next action using MPC.
        
        Args:
            z_t: Current latent state (D,) or (1, D)
            z_goal: Goal embedding (D,) or (1, D)
            memory_bank: Optional episodic memory bank
            alpha: Goal cost weight
            beta: Memory cost weight
            memory_mode: Memory cost mode ('attractive', 'repulsive', 'combined')
        
        Returns:
            Tuple of (best_action: int, info: dict)
        """
        # Handle input shapes
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)  # (1, D)
        if z_goal.ndim == 1:
            z_goal = z_goal.unsqueeze(0)  # (1, D)
        
        z_t = z_t.to(self.device)
        z_goal = z_goal.to(self.device)
        
        # Sample action sequences
        action_sequences = self._sample_action_sequences()  # (N, H)
        
        # Roll out dynamics for all sequences
        z_rollouts = []
        for seq in action_sequences:
            # Expand z_t to batch size 1
            z_init = z_t.expand(1, -1)  # (1, D)
            actions = torch.tensor(seq, device=self.device).unsqueeze(0)  # (1, H)
            
            # Rollout
            z_rollout = self.dynamics_model.rollout(z_init, actions, horizon=self.horizon)  # (1, H+1, D)
            z_rollouts.append(z_rollout.squeeze(0))  # (H+1, D)
        
        z_rollouts = torch.stack(z_rollouts, dim=0)  # (N, H+1, D)
        
        # Compute cost for each rollout (using final predicted state)
        z_final = z_rollouts[:, -1, :]  # (N, D) - final predicted states
        
        costs = torch.zeros(self.num_samples, device=self.device)
        
        # Goal cost
        goal_costs = goal_cost(z_final, z_goal)  # (N,)
        costs = costs + alpha * goal_costs
        
        # Memory cost (if memory bank provided)
        if memory_bank is not None:
            mem_costs = memory_cost(z_final, memory_bank, mode=memory_mode, alpha=alpha, beta=beta)  # (N,)
            costs = costs + beta * mem_costs
        
        # Select best action sequence
        best_idx = costs.argmin().item()
        best_action = action_sequences[best_idx][0]  # First action of best sequence
        
        # Prepare info dict
        info = {
            "best_cost": costs[best_idx].item(),
            "all_costs": costs.cpu().numpy(),
            "best_sequence": action_sequences[best_idx],
            "best_rollout": z_rollouts[best_idx].cpu().numpy(),
        }
        
        return best_action, info
    
    def _sample_action_sequences(self) -> np.ndarray:
        """
        Sample random action sequences.
        
        Returns:
            Action sequences: (N, H) array of action indices
        """
        sequences = np.random.randint(0, self.num_actions, size=(self.num_samples, self.horizon))
        return sequences
    
    def plan_with_cem(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        memory_bank: Optional[EpisodicMemory] = None,
        alpha: float = 1.0,
        beta: float = 1.0,
        memory_mode: str = "combined",
        cem_steps: int = 10,
        topk: int = 10,
    ) -> Tuple[torch.Tensor, dict]:
        """
        Plan using Cross-Entropy Method (CEM) for iterative refinement.
        
        Args:
            z_t: Current latent state
            z_goal: Goal embedding
            memory_bank: Optional episodic memory bank
            alpha: Goal cost weight
            beta: Memory cost weight
            memory_mode: Memory cost mode
            cem_steps: Number of CEM iterations
            topk: Number of top sequences to use for distribution update
        
        Returns:
            Tuple of (best_action: int, info: dict)
        """
        # Initialize distribution over action sequences
        # For discrete actions, maintain probability distribution
        action_probs = np.ones((self.horizon, self.num_actions)) / self.num_actions  # (H, num_actions)
        
        for step in range(cem_steps):
            # Sample sequences from current distribution
            action_sequences = []
            for h in range(self.horizon):
                probs = action_probs[h]
                actions_h = np.random.choice(self.num_actions, size=self.num_samples, p=probs)
                action_sequences.append(actions_h)
            action_sequences = np.stack(action_sequences, axis=1)  # (N, H)
            
            # Evaluate sequences (same as plan method)
            z_t_expanded = z_t.to(self.device)
            if z_t_expanded.ndim == 1:
                z_t_expanded = z_t_expanded.unsqueeze(0)
            
            z_rollouts = []
            for seq in action_sequences:
                z_init = z_t_expanded.expand(1, -1)
                actions = torch.tensor(seq, device=self.device).unsqueeze(0)
                z_rollout = self.dynamics_model.rollout(z_init, actions, horizon=self.horizon)
                z_rollouts.append(z_rollout.squeeze(0))
            
            z_rollouts = torch.stack(z_rollouts, dim=0)
            z_final = z_rollouts[:, -1, :]
            
            costs = torch.zeros(self.num_samples, device=self.device)
            goal_costs = goal_cost(z_final, z_goal)
            costs = costs + alpha * goal_costs
            
            if memory_bank is not None:
                mem_costs = memory_cost(z_final, memory_bank, mode=memory_mode, alpha=alpha, beta=beta)
                costs = costs + beta * mem_costs
            
            # Select top-k sequences
            topk_indices = costs.topk(topk, largest=False).indices.cpu().numpy()
            topk_sequences = action_sequences[topk_indices]  # (topk, H)
            
            # Update distribution based on top-k
            for h in range(self.horizon):
                # Count action frequencies in top-k sequences
                action_counts = np.bincount(topk_sequences[:, h], minlength=self.num_actions)
                # Update probabilities with momentum
                action_probs[h] = 0.9 * action_probs[h] + 0.1 * (action_counts / topk)
                # Normalize
                action_probs[h] = action_probs[h] / action_probs[h].sum()
        
        # Final action: most likely action at first step
        best_action = action_probs[0].argmax()
        
        info = {
            "action_probs": action_probs,
            "final_cost": costs.min().item(),
        }
        
        return best_action, info

