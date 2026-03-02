"""Tiny Transformer dynamics head for latent state prediction."""

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DynamicsHead(nn.Module):
    """
    Tiny Transformer dynamics head.
    
    Predicts: Δz_t = f(z_t, a_t) where ẑ_{t+1} = z_t + Δz_t
    """
    
    def __init__(
        self,
        latent_dim: int,
        num_actions: int = 4,
        model_dim: int = 256,
        num_layers: int = 2,
        num_heads: int = 4,
        ffn_dim: int = 512,
        dropout: float = 0.1,
    ):
        """
        Initialize dynamics head.
        
        Args:
            latent_dim: Dimension of latent state z_t (V-JEPA2 embedding dim)
            num_actions: Number of discrete actions
            model_dim: Transformer model dimension
            num_layers: Number of transformer layers
            num_heads: Number of attention heads
            ffn_dim: Feed-forward network dimension
            dropout: Dropout rate
        """
        super().__init__()
        self.latent_dim = latent_dim
        self.model_dim = model_dim
        self.num_actions = num_actions
        
        # Tokenization
        # State token: Linear projection z_t → (B, 1, model_dim)
        self.state_projection = nn.Linear(latent_dim, model_dim)
        
        # Action token: Learned embedding table a_t → (B, 1, model_dim)
        self.action_embedding = nn.Embedding(num_actions, model_dim)

        # Optional goal conditioning projection for TD-MPC style heads.
        # When z_goal is provided, it is projected and added to state token.
        self.goal_projection = nn.Linear(latent_dim, model_dim)
        
        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=ffn_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        # Output head: predict delta
        self.output_head = nn.Linear(model_dim, latent_dim)

        # TD-MPC style auxiliary heads (additive; latent_mpc can ignore these).
        self.reward_head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, 1),
        )
        self.value_head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, 1),
        )
        self.policy_head = nn.Sequential(
            nn.Linear(model_dim, model_dim),
            nn.GELU(),
            nn.Linear(model_dim, num_actions),
        )
        
        # LayerNorm for output
        self.norm = nn.LayerNorm(latent_dim)

    def _prepare_inputs(
        self,
        z_t: torch.Tensor,
        a_t: Optional[torch.Tensor] = None,
        z_goal: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        """Normalize input tensor shapes for batch-first processing."""
        if z_t.ndim == 3:
            z_t = z_t.squeeze(1)  # (B, D)
        if a_t is not None and a_t.ndim == 2:
            a_t = a_t.squeeze(1)  # (B,)
        if z_goal is not None and z_goal.ndim == 1:
            z_goal = z_goal.unsqueeze(0)  # (1, D)
        if z_goal is not None and z_goal.shape[0] == 1 and z_t.shape[0] > 1:
            z_goal = z_goal.expand(z_t.shape[0], -1)  # (B, D)
        return z_t, a_t, z_goal

    def _encode_tokens(
        self,
        z_t: torch.Tensor,
        a_t: Optional[torch.Tensor] = None,
        z_goal: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Encode state/action (and optional goal) into transformer token outputs.

        Returns:
            Tuple of (state_output, action_output_or_none), each shape (B, model_dim)
        """
        z_t, a_t, z_goal = self._prepare_inputs(z_t=z_t, a_t=a_t, z_goal=z_goal)

        # State token: (B, 1, model_dim)
        state_token = self.state_projection(z_t)
        if z_goal is not None:
            state_token = state_token + self.goal_projection(z_goal)
        state_token = state_token.unsqueeze(1)

        if a_t is None:
            # State-only path (value/policy)
            tokens = self.transformer(state_token)  # (B, 1, model_dim)
            state_output = tokens[:, 0, :]
            return state_output, None

        # Action-conditioned path
        action_token = self.action_embedding(a_t).unsqueeze(1)  # (B, 1, model_dim)
        tokens = torch.cat([state_token, action_token], dim=1)  # (B, 2, model_dim)
        tokens = self.transformer(tokens)
        state_output = tokens[:, 0, :]
        action_output = tokens[:, 1, :]
        return state_output, action_output
    
    def forward(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict delta: Δz_t = f(z_t, a_t)
        
        Args:
            z_t: Current latent state (B, D) or (B, 1, D)
            a_t: Action index (B,) or (B, 1)
            z_goal: Optional goal embedding for conditioning (B, D) or (1, D)
        
        Returns:
            Predicted delta Δz_t: (B, D)
        """
        state_output, _ = self._encode_tokens(z_t=z_t, a_t=a_t, z_goal=z_goal)
        
        # Predict delta
        delta = self.output_head(state_output)  # (B, latent_dim)
        delta = self.norm(delta)
        
        return delta
    
    def predict_next(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict next latent state: ẑ_{t+1} = z_t + Δz_t
        
        Args:
            z_t: Current latent state (B, D)
            a_t: Action index (B,)
            z_goal: Optional goal embedding for conditioning (B, D) or (1, D)
        
        Returns:
            Predicted next state ẑ_{t+1}: (B, D)
        """
        delta = self.forward(z_t, a_t, z_goal=z_goal)
        z_next = z_t + delta
        return z_next

    def predict_reward(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict scalar reward for transition at state-action pair.

        Returns:
            Reward prediction: (B,)
        """
        _, action_output = self._encode_tokens(z_t=z_t, a_t=a_t, z_goal=z_goal)
        reward = self.reward_head(action_output).squeeze(-1)
        return reward

    def predict_value(
        self,
        z_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict scalar state value.

        Returns:
            Value prediction: (B,)
        """
        state_output, _ = self._encode_tokens(z_t=z_t, a_t=None, z_goal=z_goal)
        value = self.value_head(state_output).squeeze(-1)
        return value

    def predict_policy(
        self,
        z_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        Predict policy logits over discrete actions.

        Returns:
            Policy logits: (B, num_actions)
        """
        state_output, _ = self._encode_tokens(z_t=z_t, a_t=None, z_goal=z_goal)
        logits = self.policy_head(state_output)
        return logits

    def forward_all(
        self,
        z_t: torch.Tensor,
        a_t: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Joint forward pass for TD-MPC style training/inference.

        Returns:
            Tuple of:
              - delta: (B, latent_dim)
              - reward: (B,)
              - value: (B,)
              - policy_logits: (B, num_actions)
        """
        state_output, action_output = self._encode_tokens(z_t=z_t, a_t=a_t, z_goal=z_goal)
        delta = self.norm(self.output_head(state_output))
        reward = self.reward_head(action_output).squeeze(-1)
        value = self.value_head(state_output).squeeze(-1)
        policy_logits = self.policy_head(state_output)
        return delta, reward, value, policy_logits
    
    def rollout(
        self,
        z_init: torch.Tensor,
        actions: torch.Tensor,
        z_goal: Optional[torch.Tensor] = None,
        horizon: Optional[int] = None,
    ) -> torch.Tensor:
        """
        Roll out dynamics for multiple steps.
        
        Args:
            z_init: Initial latent state (B, D)
            actions: Action sequence (B, H) or (H,)
            z_goal: Optional goal embedding for conditioning (B, D) or (1, D)
            horizon: Rollout horizon (if None, uses actions.shape[-1])
        
        Returns:
            Rolled out states: (B, H+1, D) or (H+1, D)
        """
        # Handle input shapes
        if z_init.ndim == 1:
            z_init = z_init.unsqueeze(0)  # (1, D)
            single_batch = True
        else:
            single_batch = False
        
        if actions.ndim == 1:
            actions = actions.unsqueeze(0)  # (1, H)
        
        B = z_init.shape[0]
        H = actions.shape[1] if horizon is None else horizon
        
        # Initialize rollout
        z_rollout = [z_init]
        z_current = z_init
        
        # Roll out step by step
        for h in range(H):
            a_h = actions[:, h]  # (B,)
            z_next = self.predict_next(z_current, a_h, z_goal=z_goal)
            z_rollout.append(z_next)
            z_current = z_next
        
        # Stack: (B, H+1, D)
        z_rollout = torch.stack(z_rollout, dim=1)
        
        if single_batch:
            z_rollout = z_rollout.squeeze(0)  # (H+1, D)
        
        return z_rollout

