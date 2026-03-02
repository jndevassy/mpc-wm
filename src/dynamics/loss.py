"""Multi-step predictive loss for dynamics training."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiStepLoss(nn.Module):
    """
    Multi-step predictive loss with exponential decay weights.
    
    Loss: L = Σ_{k=1..K} w_k · || ẑ_{t+k} - z_{t+k} ||²
    where w_k = exp(-λ · (k-1))
    """
    
    def __init__(self, lambda_decay: float = 0.5, reduction: str = "mean"):
        """
        Initialize multi-step loss.
        
        Args:
            lambda_decay: Decay rate λ for exponential weighting
            reduction: 'mean' or 'sum'
        """
        super().__init__()
        self.lambda_decay = lambda_decay
        self.reduction = reduction
    
    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute multi-step loss.
        
        Args:
            z_pred: Predicted latents from unrolled dynamics (B, K+1, D)
                   z_pred[:, 0] is initial state, z_pred[:, 1:] are predictions
            z_target: Ground-truth latents (B, K+1, D)
        
        Returns:
            Loss scalar
        """
        # z_pred and z_target should be (B, K+1, D)
        # We compare z_pred[:, 1:] with z_target[:, 1:]
        # (skip initial state which is the same)
        
        K = z_pred.shape[1] - 1
        
        total_loss = 0.0
        
        for k in range(1, K + 1):
            # Weight: w_k = exp(-λ · (k-1))
            weight = torch.exp(-self.lambda_decay * (k - 1))
            
            # MSE at horizon k
            pred_k = z_pred[:, k, :]  # (B, D)
            target_k = z_target[:, k, :]  # (B, D)
            
            mse_k = F.mse_loss(pred_k, target_k, reduction="none")  # (B, D)
            mse_k = mse_k.mean(dim=1)  # (B,) - mean over D dimension
            
            # Weighted contribution
            total_loss = total_loss + weight * mse_k
        
        if self.reduction == "mean":
            return total_loss.mean()
        elif self.reduction == "sum":
            return total_loss.sum()
        else:
            return total_loss


class TDMPCLoss(nn.Module):
    """
    Joint TD-MPC style loss:
      - dynamics multi-step loss
      - reward regression loss
      - temporal-difference value loss
      - policy imitation loss (cross-entropy on offline actions)
    """

    def __init__(
        self,
        lambda_decay: float = 0.5,
        gamma: float = 0.99,
        lambda_dyn: float = 1.0,
        lambda_reward: float = 0.5,
        lambda_value: float = 0.5,
        lambda_policy: float = 0.1,
    ):
        super().__init__()
        self.dynamics_loss = MultiStepLoss(lambda_decay=lambda_decay, reduction="mean")
        self.gamma = gamma
        self.lambda_dyn = lambda_dyn
        self.lambda_reward = lambda_reward
        self.lambda_value = lambda_value
        self.lambda_policy = lambda_policy

    def forward(
        self,
        z_pred: torch.Tensor,
        z_target: torch.Tensor,
        reward_pred: torch.Tensor,
        reward_target: torch.Tensor,
        value_pred: torch.Tensor,
        value_target_next: torch.Tensor,
        policy_logits: torch.Tensor,
        action_target: torch.Tensor,
    ) -> tuple[torch.Tensor, dict]:
        """
        Args:
            z_pred: (B, K+1, D)
            z_target: (B, K+1, D)
            reward_pred: (B, K)
            reward_target: (B, K)
            value_pred: (B, K)
            value_target_next: (B, K)  # bootstrap target V(z_{k+1}) from target network
            policy_logits: (B, K, A)
            action_target: (B, K)
        Returns:
            total_loss and component dict
        """
        # 1) Dynamics
        loss_dyn = self.dynamics_loss(z_pred, z_target)

        # 2) Reward regression
        loss_reward = F.mse_loss(reward_pred, reward_target)

        # 3) TD value loss
        td_target = reward_target + self.gamma * value_target_next
        loss_value = F.mse_loss(value_pred, td_target.detach())

        # 4) Policy imitation (offline actions)
        B, K, A = policy_logits.shape
        loss_policy = F.cross_entropy(
            policy_logits.reshape(B * K, A),
            action_target.reshape(B * K),
        )

        total = (
            self.lambda_dyn * loss_dyn
            + self.lambda_reward * loss_reward
            + self.lambda_value * loss_value
            + self.lambda_policy * loss_policy
        )
        metrics = {
            "loss_total": total.detach(),
            "loss_dyn": loss_dyn.detach(),
            "loss_reward": loss_reward.detach(),
            "loss_value": loss_value.detach(),
            "loss_policy": loss_policy.detach(),
        }
        return total, metrics

