"""Latent space dataset for dynamics training."""

from typing import Dict, List, Optional, Tuple
import torch
from torch.utils.data import Dataset
import numpy as np

from .hab3_loader import load_hab3_episodes, extract_trajectories
from ..perception import VJEPA2Encoder


class LatentTrajectoryDataset(Dataset):
    """
    Dataset of latent trajectories for multi-step predictive training.
    
    Generates sequences: (z_t, a_t, z_{t+1}, ..., z_{t+K})
    """
    
    def __init__(
        self,
        episodes: Optional[List[Dict]] = None,
        latent_trajectories: Optional[List[Dict]] = None,
        encoder: Optional[VJEPA2Encoder] = None,
        sequence_length: int = 5,
        stride: int = 1,
        pre_encode: bool = True,
        device: str = "cuda",
    ):
        """
        Initialize latent trajectory dataset.
        
        Args:
            episodes: Raw episodes from hab3_loader (if not using pre-encoded)
            latent_trajectories: Pre-encoded latent trajectories (if available)
            encoder: V-JEPA2 encoder for on-the-fly encoding
            sequence_length: K (number of steps to predict)
            stride: Stride for sampling sequences
            pre_encode: Whether to pre-encode all episodes (faster)
            device: Device for encoding
        """
        self.sequence_length = sequence_length
        self.stride = stride
        self.device = device
        
        if latent_trajectories is not None:
            # Use pre-encoded trajectories
            self.latent_trajectories = latent_trajectories
            self.encoder = None
        elif episodes is not None:
            # Encode episodes
            if encoder is None:
                raise ValueError("encoder required when episodes provided")
            self.encoder = encoder
            
            if pre_encode:
                # Pre-encode all episodes
                self.latent_trajectories = self._encode_episodes(episodes)
            else:
                # Store raw episodes for on-the-fly encoding
                self.episodes = episodes
                self.latent_trajectories = None
        else:
            raise ValueError("Either episodes or latent_trajectories must be provided")
        
        # Generate sequence indices
        self.sequences = self._generate_sequences()
    
    def _encode_episodes(self, episodes: List[Dict]) -> List[Dict]:
        """Pre-encode all episodes to latent space."""
        latent_trajectories = []
        
        for episode in episodes:
            observations = episode["observations"]
            actions = episode["actions"]
            episode_id = episode["episode_id"]
            outcome = episode.get("outcome", None)
            
            # Encode observations
            latent_states = []
            for obs in observations:
                if isinstance(obs, np.ndarray):
                    obs = torch.from_numpy(obs).float()
                z = self.encoder.encode_frame(obs)
                latent_states.append(z.cpu().numpy())
            
            latent_trajectory = {
                "latent_states": np.array(latent_states),  # (T, D)
                "actions": actions,
                "episode_id": episode_id,
                "outcome": outcome,
            }
            latent_trajectories.append(latent_trajectory)
        
        return latent_trajectories
    
    def _generate_sequences(self) -> List[Tuple[int, int, int]]:
        """
        Generate sequence indices: (episode_idx, start_idx, end_idx).
        
        Returns:
            List of (episode_idx, start_idx, end_idx) tuples
        """
        sequences = []
        
        trajectories = self.latent_trajectories if self.latent_trajectories else self.episodes
        
        for ep_idx, traj in enumerate(trajectories):
            if self.latent_trajectories:
                traj_len = len(traj["latent_states"])
            else:
                traj_len = len(traj["observations"])
            
            # Generate sequences with stride
            for start_idx in range(0, traj_len - self.sequence_length, self.stride):
                end_idx = start_idx + self.sequence_length + 1  # +1 for initial state
                if end_idx <= traj_len:
                    sequences.append((ep_idx, start_idx, end_idx))
        
        return sequences
    
    def __len__(self) -> int:
        return len(self.sequences)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """
        Get a sequence for multi-step prediction.
        
        Returns:
            Dictionary with:
            - 'z': (K+1, D) ground-truth latents
            - 'a': (K,) discrete action indices
            - 'episode_id': str
        """
        ep_idx, start_idx, end_idx = self.sequences[idx]
        is_terminal_segment = False
        outcome = None
        
        if self.latent_trajectories:
            # Use pre-encoded latents
            traj = self.latent_trajectories[ep_idx]
            latent_states = traj["latent_states"][start_idx:end_idx]  # (K+1, D)
            actions = traj["actions"][start_idx:end_idx-1]  # (K,)
            episode_id = traj["episode_id"]
            outcome = traj.get("outcome", None)
            is_terminal_segment = end_idx == len(traj["latent_states"])
        else:
            # Encode on-the-fly
            traj = self.episodes[ep_idx]
            observations = traj["observations"][start_idx:end_idx]
            actions = traj["actions"][start_idx:end_idx-1]
            episode_id = traj["episode_id"]
            outcome = traj.get("outcome", None)
            is_terminal_segment = end_idx == len(traj["observations"])
            
            # Encode observations
            latent_states = []
            for obs in observations:
                if isinstance(obs, np.ndarray):
                    obs = torch.from_numpy(obs).float()
                z = self.encoder.encode_frame(obs)
                latent_states.append(z.cpu().numpy())
            latent_states = np.array(latent_states)
        
        # Convert to tensors
        z = torch.from_numpy(latent_states).float()  # (K+1, D)
        
        # Convert actions to indices if needed
        if isinstance(actions[0], str):
            from .hab3_loader import action_to_index
            actions = [action_to_index(a) for a in actions]
        a = torch.tensor(actions, dtype=torch.long)  # (K,)

        # Simple sparse reward target for td_mpc training:
        # assign terminal +/-1 reward on final step if this segment ends the episode.
        r = torch.zeros(a.shape[0], dtype=torch.float32)
        if is_terminal_segment:
            if outcome == "success" or (isinstance(outcome, (int, float)) and outcome > 0):
                r[-1] = 1.0
            elif outcome == "failure" or (isinstance(outcome, (int, float)) and outcome <= 0):
                r[-1] = -1.0
        
        return {
            "z": z,  # (K+1, D)
            "a": a,  # (K,)
            "r": r,  # (K,)
            "episode_id": episode_id,
        }

