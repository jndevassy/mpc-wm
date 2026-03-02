"""Training script for dynamics head."""

import copy
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import argparse
from pathlib import Path
from typing import Optional

from ..dynamics import DynamicsHead, MultiStepLoss, TDMPCLoss
from ..data import LatentTrajectoryDataset, load_hab3_episodes
from ..perception import VJEPA2Encoder


def train_dynamics(
    encoder: VJEPA2Encoder,
    dataset: LatentTrajectoryDataset,
    latent_dim: int,
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    device: str = "cuda",
    save_dir: Optional[Path] = None,
    lambda_decay: float = 0.5,
):
    """
    Train dynamics head on latent trajectories.
    
    Args:
        encoder: V-JEPA2 encoder (for reference, not trained)
        dataset: Latent trajectory dataset
        latent_dim: Latent dimension
        num_epochs: Number of training epochs
        batch_size: Batch size
        learning_rate: Learning rate
        device: Device for training
        save_dir: Directory to save checkpoints
        lambda_decay: Decay rate for multi-step loss
    """
    # Create data loader
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )
    
    # Initialize dynamics model
    dynamics_model = DynamicsHead(
        latent_dim=latent_dim,
        num_actions=4,  # MOVE_FORWARD, TURN_LEFT, TURN_RIGHT, STOP
        model_dim=256,
        num_layers=2,
        num_heads=4,
        ffn_dim=512,
        dropout=0.1,
    ).to(device)
    
    # Loss and optimizer
    criterion = MultiStepLoss(lambda_decay=lambda_decay)
    optimizer = optim.AdamW(dynamics_model.parameters(), lr=learning_rate, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)
    
    # Training loop
    dynamics_model.train()
    for epoch in range(num_epochs):
        total_loss = 0.0
        num_batches = 0
        
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{num_epochs}")
        for batch in pbar:
            z = batch["z"].to(device)  # (B, K+1, D)
            a = batch["a"].to(device)  # (B, K)
            
            B, K_plus_1, D = z.shape
            K = K_plus_1 - 1
            
            # Unroll dynamics for multi-step prediction
            z_pred = z[:, 0, :]  # Initial state (B, D)
            z_pred_list = [z_pred]
            
            for k in range(K):
                a_k = a[:, k]  # (B,)
                z_next = dynamics_model.predict_next(z_pred, a_k)
                z_pred_list.append(z_next)
                z_pred = z_next  # Use predicted state (no teacher forcing)
            
            z_pred = torch.stack(z_pred_list, dim=1)  # (B, K+1, D)
            
            # Compute loss
            loss = criterion(z_pred, z)
            
            # Backward
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(dynamics_model.parameters(), max_norm=1.0)
            optimizer.step()
            
            total_loss += loss.item()
            num_batches += 1
            pbar.set_postfix({"loss": loss.item()})
        
        avg_loss = total_loss / num_batches
        print(f"Epoch {epoch+1}/{num_epochs}, Average Loss: {avg_loss:.6f}")
        
        scheduler.step()
        
        # Save checkpoint
        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": dynamics_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss": avg_loss,
            }
            torch.save(checkpoint, save_dir / f"dynamics_epoch_{epoch+1}.pt")
    
    return dynamics_model


def _update_target_network(
    model: nn.Module,
    target_model: nn.Module,
    tau: float = 0.005,
):
    """EMA update for target network parameters."""
    with torch.no_grad():
        for p, p_tgt in zip(model.parameters(), target_model.parameters()):
            p_tgt.data.mul_(1.0 - tau).add_(tau * p.data)


def train_tdmpc(
    dataset: LatentTrajectoryDataset,
    latent_dim: int,
    num_epochs: int = 10,
    batch_size: int = 32,
    learning_rate: float = 1e-4,
    device: str = "cuda",
    save_dir: Optional[Path] = None,
    lambda_decay: float = 0.5,
    gamma: float = 0.99,
    tau: float = 0.005,
):
    """
    Train TD-MPC style model with joint losses (dynamics, reward, value, policy).
    """
    dataloader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=4,
        pin_memory=True,
    )

    model = DynamicsHead(
        latent_dim=latent_dim,
        num_actions=4,
        model_dim=256,
        num_layers=2,
        num_heads=4,
        ffn_dim=512,
        dropout=0.1,
    ).to(device)
    target_model = copy.deepcopy(model).to(device)
    target_model.eval()

    criterion = TDMPCLoss(lambda_decay=lambda_decay, gamma=gamma)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-6)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=num_epochs)

    model.train()
    for epoch in range(num_epochs):
        totals = {
            "loss_total": 0.0,
            "loss_dyn": 0.0,
            "loss_reward": 0.0,
            "loss_value": 0.0,
            "loss_policy": 0.0,
        }
        num_batches = 0

        pbar = tqdm(dataloader, desc=f"[td_mpc] Epoch {epoch+1}/{num_epochs}")
        for batch in pbar:
            z = batch["z"].to(device)  # (B, K+1, D)
            a = batch["a"].to(device)  # (B, K)
            r = batch["r"].to(device)  # (B, K)

            B, K_plus_1, _ = z.shape
            K = K_plus_1 - 1

            # Unroll model heads over K transitions.
            z_current = z[:, 0, :]  # (B, D)
            z_pred_list = [z_current]
            reward_pred_list = []
            value_pred_list = []
            value_target_next_list = []
            policy_logits_list = []

            for k in range(K):
                a_k = a[:, k]

                # No goal conditioning in baseline td_mpc training path.
                delta_k, reward_k, value_k, logits_k = model.forward_all(z_current, a_k, z_goal=None)
                z_next = z_current + delta_k

                with torch.no_grad():
                    value_next_tgt = target_model.predict_value(z_next, z_goal=None)

                z_pred_list.append(z_next)
                reward_pred_list.append(reward_k)
                value_pred_list.append(value_k)
                value_target_next_list.append(value_next_tgt)
                policy_logits_list.append(logits_k)
                z_current = z_next

            z_pred = torch.stack(z_pred_list, dim=1)  # (B, K+1, D)
            reward_pred = torch.stack(reward_pred_list, dim=1)  # (B, K)
            value_pred = torch.stack(value_pred_list, dim=1)  # (B, K)
            value_target_next = torch.stack(value_target_next_list, dim=1)  # (B, K)
            policy_logits = torch.stack(policy_logits_list, dim=1)  # (B, K, A)

            loss, metrics = criterion(
                z_pred=z_pred,
                z_target=z,
                reward_pred=reward_pred,
                reward_target=r,
                value_pred=value_pred,
                value_target_next=value_target_next,
                policy_logits=policy_logits,
                action_target=a,
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            _update_target_network(model, target_model, tau=tau)

            totals["loss_total"] += metrics["loss_total"].item()
            totals["loss_dyn"] += metrics["loss_dyn"].item()
            totals["loss_reward"] += metrics["loss_reward"].item()
            totals["loss_value"] += metrics["loss_value"].item()
            totals["loss_policy"] += metrics["loss_policy"].item()
            num_batches += 1
            pbar.set_postfix(
                {
                    "total": f"{metrics['loss_total'].item():.4f}",
                    "dyn": f"{metrics['loss_dyn'].item():.4f}",
                    "rew": f"{metrics['loss_reward'].item():.4f}",
                    "val": f"{metrics['loss_value'].item():.4f}",
                    "pi": f"{metrics['loss_policy'].item():.4f}",
                }
            )

        mean_total = totals["loss_total"] / max(num_batches, 1)
        mean_dyn = totals["loss_dyn"] / max(num_batches, 1)
        mean_rew = totals["loss_reward"] / max(num_batches, 1)
        mean_val = totals["loss_value"] / max(num_batches, 1)
        mean_pi = totals["loss_policy"] / max(num_batches, 1)
        print(
            f"[td_mpc] Epoch {epoch+1}/{num_epochs} "
            f"total={mean_total:.6f} dyn={mean_dyn:.6f} "
            f"rew={mean_rew:.6f} val={mean_val:.6f} pi={mean_pi:.6f}"
        )

        scheduler.step()

        if save_dir is not None:
            save_dir.mkdir(parents=True, exist_ok=True)
            checkpoint = {
                "epoch": epoch + 1,
                "model_state_dict": model.state_dict(),
                "target_model_state_dict": target_model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "loss_total": mean_total,
                "loss_dyn": mean_dyn,
                "loss_reward": mean_rew,
                "loss_value": mean_val,
                "loss_policy": mean_pi,
                "training_mode": "td_mpc",
            }
            torch.save(checkpoint, save_dir / f"tdmpc_epoch_{epoch+1}.pt")

    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", type=str, default="latent_mpc", choices=["latent_mpc", "td_mpc"])
    parser.add_argument("--num_epochs", type=int, default=10)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--learning_rate", type=float, default=1e-4)
    parser.add_argument("--lambda_decay", type=float, default=0.5)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--tau", type=float, default=0.005)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--save_dir", type=str, default="checkpoints")
    args = parser.parse_args()
    
    # Load encoder
    encoder = VJEPA2Encoder(device=args.device)
    latent_dim = encoder.embed_dim
    
    # Load data
    episodes = load_hab3_episodes(split="train")
    dataset = LatentTrajectoryDataset(
        episodes=episodes,
        encoder=encoder,
        sequence_length=5,
        pre_encode=True,
        device=args.device,
    )
    
    # Train
    if args.mode == "latent_mpc":
        model = train_dynamics(
            encoder=encoder,
            dataset=dataset,
            latent_dim=latent_dim,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
            save_dir=Path(args.save_dir),
            lambda_decay=args.lambda_decay,
        )
    else:
        model = train_tdmpc(
            dataset=dataset,
            latent_dim=latent_dim,
            num_epochs=args.num_epochs,
            batch_size=args.batch_size,
            learning_rate=args.learning_rate,
            device=args.device,
            save_dir=Path(args.save_dir),
            lambda_decay=args.lambda_decay,
            gamma=args.gamma,
            tau=args.tau,
        )

