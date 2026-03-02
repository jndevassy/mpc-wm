"""TD-MPC style planner using discrete MPPI with policy priors."""

from typing import Optional, Tuple

import numpy as np
import torch

from ..dynamics import DynamicsHead
from ..memory import EpisodicMemory
from .cost import memory_cost


class TDMPCPlanner:
    """
    TD-MPC style planner:
      - action-sequence prior from learned policy logits
      - discrete MPPI refinement with soft weighting
      - learned reward + terminal value as primary objective
      - optional episodic memory auxiliary cost
    """

    def __init__(
        self,
        dynamics_model: DynamicsHead,
        horizon: int = 5,
        num_samples: int = 100,
        temperature: float = 0.5,
        num_iterations: int = 6,
        momentum: float = 0.1,
        discount: float = 0.99,
        device: str = "cuda",
    ):
        self.dynamics_model = dynamics_model
        self.horizon = horizon
        self.num_samples = num_samples
        self.temperature = temperature
        self.num_iterations = num_iterations
        self.momentum = momentum
        self.discount = discount
        self.device = device
        self.num_actions = dynamics_model.action_embedding.num_embeddings

    def _init_logits_prior(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
    ) -> torch.Tensor:
        """Initialize per-step action logits from the model policy prior."""
        with torch.no_grad():
            logits_0 = self.dynamics_model.predict_policy(z_t, z_goal=z_goal)  # (B, A)
        # Single-batch planning path.
        logits_0 = logits_0[0]  # (A,)
        return logits_0.unsqueeze(0).repeat(self.horizon, 1)  # (H, A)

    def _sample_sequences_from_logits(self, logits: torch.Tensor) -> np.ndarray:
        """Sample discrete action sequences from per-step categorical logits."""
        probs = torch.softmax(logits, dim=-1).detach().cpu().numpy()  # (H, A)
        seqs = []
        for h in range(self.horizon):
            a_h = np.random.choice(self.num_actions, size=self.num_samples, p=probs[h])
            seqs.append(a_h)
        return np.stack(seqs, axis=1)  # (N, H)

    def _evaluate_sequences(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        action_sequences: np.ndarray,
        memory_bank: Optional[EpisodicMemory] = None,
        beta: float = 0.0,
        memory_mode: str = "combined",
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Evaluate candidate sequences.

        Returns:
            Tuple of:
              - costs: (N,)
              - z_final: (N, D)
        """
        z_rollouts = []
        running_returns = []

        for seq in action_sequences:
            z_current = z_t.expand(1, -1)  # (1, D)
            returns = torch.zeros(1, device=self.device)
            discount = 1.0

            for h in range(self.horizon):
                a_h = torch.tensor([seq[h]], device=self.device, dtype=torch.long)
                reward_h = self.dynamics_model.predict_reward(z_current, a_h, z_goal=z_goal)  # (1,)
                returns = returns + discount * reward_h
                z_current = self.dynamics_model.predict_next(z_current, a_h, z_goal=z_goal)
                discount *= self.discount

            value_terminal = self.dynamics_model.predict_value(z_current, z_goal=z_goal)  # (1,)
            returns = returns + discount * value_terminal
            z_rollouts.append(z_current.squeeze(0))
            running_returns.append(returns.squeeze(0))

        z_final = torch.stack(z_rollouts, dim=0)  # (N, D)
        returns = torch.stack(running_returns, dim=0)  # (N,)

        # Convert to minimization objective for MPPI.
        costs = -returns

        if memory_bank is not None and beta > 0.0:
            costs = costs + beta * memory_cost(
                z_pred=z_final,
                memory_bank=memory_bank,
                mode=memory_mode,
            )

        return costs, z_final

    def _update_logits_mppi(
        self,
        logits: torch.Tensor,
        action_sequences: np.ndarray,
        costs: torch.Tensor,
    ) -> torch.Tensor:
        """
        Update per-step logits with MPPI soft weights.
        """
        # Stable softmax over negative costs.
        normed_costs = costs - costs.min()
        weights = torch.softmax(-normed_costs / max(self.temperature, 1e-6), dim=0)  # (N,)

        seqs_t = torch.tensor(action_sequences, device=self.device, dtype=torch.long)  # (N, H)
        updated_logits = logits.clone()
        for h in range(self.horizon):
            # Weighted action frequencies at step h.
            probs_h = torch.zeros(self.num_actions, device=self.device)
            for a_idx in range(self.num_actions):
                mask = seqs_t[:, h] == a_idx
                if mask.any():
                    probs_h[a_idx] = weights[mask].sum()
            probs_h = probs_h / probs_h.sum().clamp(min=1e-8)
            logits_h_new = torch.log(probs_h.clamp(min=1e-8))
            updated_logits[h] = (1.0 - self.momentum) * logits[h] + self.momentum * logits_h_new
        return updated_logits

    def plan(
        self,
        z_t: torch.Tensor,
        z_goal: torch.Tensor,
        memory_bank: Optional[EpisodicMemory] = None,
        alpha: float = 1.0,  # kept for signature parity
        beta: float = 0.0,
        memory_mode: str = "combined",
    ) -> Tuple[int, dict]:
        """
        Plan next action with TD-MPC style discrete MPPI.
        """
        if z_t.ndim == 1:
            z_t = z_t.unsqueeze(0)
        if z_goal.ndim == 1:
            z_goal = z_goal.unsqueeze(0)

        z_t = z_t.to(self.device)
        z_goal = z_goal.to(self.device)

        logits = self._init_logits_prior(z_t=z_t, z_goal=z_goal)  # (H, A)
        best_cost = None
        best_sequence = None
        best_z_final = None

        for _ in range(self.num_iterations):
            action_sequences = self._sample_sequences_from_logits(logits=logits)  # (N, H)
            costs, z_final = self._evaluate_sequences(
                z_t=z_t,
                z_goal=z_goal,
                action_sequences=action_sequences,
                memory_bank=memory_bank,
                beta=beta,
                memory_mode=memory_mode,
            )
            logits = self._update_logits_mppi(
                logits=logits,
                action_sequences=action_sequences,
                costs=costs,
            )

            idx = costs.argmin().item()
            if best_cost is None or costs[idx].item() < best_cost:
                best_cost = costs[idx].item()
                best_sequence = action_sequences[idx]
                best_z_final = z_final[idx]

        action_probs_t0 = torch.softmax(logits[0], dim=-1)
        best_action = int(action_probs_t0.argmax().item())
        info = {
            "best_cost": best_cost,
            "best_sequence": best_sequence,
            "best_rollout_final": best_z_final.detach().cpu().numpy() if best_z_final is not None else None,
            "action_probs_t0": action_probs_t0.detach().cpu().numpy(),
            "planner_type": "td_mpc",
            "alpha_unused": alpha,
        }
        return best_action, info

