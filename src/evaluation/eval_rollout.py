"""Open-loop rollout evaluation."""

import torch
import numpy as np
from typing import Dict, List

from ..dynamics import DynamicsHead
from ..data import LatentTrajectoryDataset


def evaluate_rollout(
    dynamics_model: DynamicsHead,
    dataset: LatentTrajectoryDataset,
    device: str = "cuda",
) -> Dict:
    """
    Evaluate open-loop rollout performance.
    
    Args:
        dynamics_model: Trained dynamics head
        dataset: Latent trajectory dataset
        device: Device for evaluation
    
    Returns:
        Dictionary with metrics:
        - mse_by_horizon: MSE at each horizon step
        - rollout_stability: Norm growth over rollout
        - action_sensitivity: Action effect magnitude
    """
    dynamics_model.eval()
    
    mse_by_horizon = []
    rollout_norms = []
    
    with torch.no_grad():
        for i in range(min(100, len(dataset))):  # Evaluate on subset
            batch = dataset[i]
            z = batch["z"].to(device)  # (K+1, D)
            a = batch["a"].to(device)  # (K,)
            
            K = a.shape[0]
            
            # Rollout
            z_pred = z[0:1, :]  # Initial state (1, D)
            z_pred_list = [z_pred]
            
            for k in range(K):
                a_k = a[k:k+1]  # (1,)
                z_next = dynamics_model.predict_next(z_pred, a_k)
                z_pred_list.append(z_next)
                z_pred = z_next
            
            z_pred = torch.cat(z_pred_list, dim=0)  # (K+1, D)
            
            # Compute MSE at each horizon
            mse_horizon = []
            for k in range(1, K + 1):
                mse = torch.mean((z_pred[k] - z[k]) ** 2).item()
                mse_horizon.append(mse)
            mse_by_horizon.append(mse_horizon)
            
            # Track norm growth
            norms = [torch.norm(z_pred[k]).item() for k in range(K + 1)]
            rollout_norms.append(norms)
    
    # Aggregate metrics
    mse_by_horizon = np.array(mse_by_horizon)  # (N, K)
    avg_mse_by_horizon = mse_by_horizon.mean(axis=0)  # (K,)
    
    rollout_norms = np.array(rollout_norms)  # (N, K+1)
    norm_growth = rollout_norms[:, -1] / (rollout_norms[:, 0] + 1e-8)  # Relative growth
    
    metrics = {
        "mse_by_horizon": avg_mse_by_horizon.tolist(),
        "rollout_stability": {
            "mean_norm_growth": float(norm_growth.mean()),
            "std_norm_growth": float(norm_growth.std()),
        },
    }
    
    return metrics

