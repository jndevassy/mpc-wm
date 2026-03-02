"""Cost functions for MPC planning."""

import torch
import torch.nn.functional as F
import numpy as np

from ..memory import EpisodicMemory


def goal_cost(z_pred: torch.Tensor, z_goal: torch.Tensor) -> torch.Tensor:
    """
    Compute goal cost: D_goal = ||z_pred - z_goal||₂
    
    Args:
        z_pred: Predicted latent state (N, D) or (D,)
        z_goal: Goal embedding (D,) or (1, D)
    
    Returns:
        Goal cost: (N,) or scalar
    """
    # Handle shapes
    if z_pred.ndim == 1:
        z_pred = z_pred.unsqueeze(0)  # (1, D)
        single = True
    else:
        single = False
    
    if z_goal.ndim == 1:
        z_goal = z_goal.unsqueeze(0)  # (1, D)
    
    # Expand z_goal to match batch size
    if z_goal.shape[0] == 1 and z_pred.shape[0] > 1:
        z_goal = z_goal.expand(z_pred.shape[0], -1)  # (N, D)
    
    # L2 distance
    cost = F.mse_loss(z_pred, z_goal, reduction="none").mean(dim=1)  # (N,)
    cost = torch.sqrt(cost)  # L2 norm
    
    if single:
        cost = cost.squeeze(0)
    
    return cost


def memory_cost(
    z_pred: torch.Tensor,
    memory_bank: EpisodicMemory,
    mode: str = "combined",
    alpha: float = 1.0,
    beta: float = 1.0,
) -> torch.Tensor:
    """
    Compute memory cost for predicted states.
    
    Args:
        z_pred: Predicted final states (N, D) or (D,)
        memory_bank: EpisodicMemory instance
        mode: 'attractive', 'repulsive', or 'combined'
        alpha: Weight for attractive term (in combined mode)
        beta: Weight for repulsive term (in combined mode)
    
    Returns:
        Memory cost: (N,) or scalar
    """
    # Handle shapes
    if z_pred.ndim == 1:
        z_pred = z_pred.unsqueeze(0)  # (1, D)
        single = True
    else:
        single = False
    
    z_pred_np = z_pred.detach().cpu().numpy()
    
    if mode == "attractive":
        success_embs = memory_bank.get_success_embeddings()  # (M_success, D)
        if len(success_embs) == 0:
            # No success memories, return zero cost
            cost = torch.zeros(z_pred.shape[0], device=z_pred.device)
        else:
            # Compute distance to closest success state
            distances = torch.cdist(z_pred, torch.from_numpy(success_embs).to(z_pred.device))  # (N, M_success)
            cost = distances.min(dim=1).values  # (N,)
    
    elif mode == "repulsive":
        fail_embs = memory_bank.get_failure_embeddings()  # (M_fail, D)
        if len(fail_embs) == 0:
            # No failure memories, return zero cost
            cost = torch.zeros(z_pred.shape[0], device=z_pred.device)
        else:
            # Compute distance to closest failure state
            distances = torch.cdist(z_pred, torch.from_numpy(fail_embs).to(z_pred.device))  # (N, M_fail)
            # Negative: closer to failure = higher cost
            cost = -distances.min(dim=1).values  # (N,)
    
    elif mode == "combined":
        success_embs = memory_bank.get_success_embeddings()
        fail_embs = memory_bank.get_failure_embeddings()
        
        d_attract = torch.zeros(z_pred.shape[0], device=z_pred.device)
        d_repel = torch.zeros(z_pred.shape[0], device=z_pred.device)
        
        if len(success_embs) > 0:
            distances = torch.cdist(z_pred, torch.from_numpy(success_embs).to(z_pred.device))
            d_attract = distances.min(dim=1).values
        
        if len(fail_embs) > 0:
            distances = torch.cdist(z_pred, torch.from_numpy(fail_embs).to(z_pred.device))
            d_repel = distances.min(dim=1).values
        
        cost = alpha * d_attract - beta * d_repel
    
    else:
        raise ValueError(f"Unknown mode: {mode}. Choose from 'attractive', 'repulsive', 'combined'")
    
    if single:
        cost = cost.squeeze(0)
    
    return cost

