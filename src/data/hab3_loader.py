"""Habitat3 episode loader from Hugging Face."""

from typing import List, Dict, Optional, Tuple
import numpy as np
from datasets import load_dataset

# Habitat3 action space mapping
ACTION_MAP = {
    "MOVE_FORWARD": 0,
    "TURN_LEFT": 1,
    "TURN_RIGHT": 2,
    "STOP": 3,
}

INDEX_TO_ACTION = {v: k for k, v in ACTION_MAP.items()}


def action_to_index(action_str: str) -> int:
    """Convert action string to index."""
    return ACTION_MAP.get(action_str.upper(), -1)


def index_to_action(idx: int) -> str:
    """Convert action index to string."""
    return INDEX_TO_ACTION.get(idx, "UNKNOWN")


def load_hab3_episodes(
    split: str = "train",
    subset: Optional[str] = None,
    cache_dir: Optional[str] = None,
) -> List[Dict]:
    """
    Load offline Habitat3 episodes from Hugging Face.
    
    Args:
        split: Dataset split ('train', 'val', 'test')
        subset: Optional subset name (e.g., 'small', 'medium')
        cache_dir: Directory to cache dataset
    
    Returns:
        List of episode dictionaries, each containing:
        - 'observations': List of RGB frames
        - 'actions': List of action strings or indices
        - 'episode_id': Unique episode identifier
        - 'outcome': Optional success/failure label
    """
    dataset_name = "ai-habitat/hab3_episodes"
    
    try:
        if subset:
            dataset = load_dataset(dataset_name, subset, split=split, cache_dir=cache_dir)
        else:
            dataset = load_dataset(dataset_name, split=split, cache_dir=cache_dir)
    except Exception as e:
        raise RuntimeError(f"Failed to load hab3_episodes: {e}")
    
    episodes = []
    for item in dataset:
        episode = {
            "observations": item.get("observations", []),
            "actions": item.get("actions", []),
            "episode_id": item.get("episode_id", f"ep_{len(episodes)}"),
            "outcome": item.get("outcome", None),  # success/failure/reward
            "metadata": item.get("metadata", {}),
        }
        episodes.append(episode)
    
    return episodes


def extract_trajectories(
    episodes: List[Dict],
    convert_actions: bool = True,
) -> List[Tuple]:
    """
    Extract (x_t, a_t, x_{t+1}, ...) trajectories from episodes.
    
    Args:
        episodes: List of episode dictionaries
        convert_actions: Whether to convert action strings to indices
    
    Returns:
        List of trajectories, each as tuple:
        (observations: List[np.ndarray], actions: List[int/str], episode_id: str, outcome: str/None)
    """
    trajectories = []
    
    for episode in episodes:
        observations = episode["observations"]
        actions = episode["actions"]
        episode_id = episode["episode_id"]
        outcome = episode.get("outcome", None)
        
        # Ensure observations and actions have same length
        min_len = min(len(observations), len(actions))
        observations = observations[:min_len]
        actions = actions[:min_len]
        
        if convert_actions:
            # Convert action strings to indices
            action_indices = [action_to_index(a) if isinstance(a, str) else a for a in actions]
        else:
            action_indices = actions
        
        trajectory = (observations, action_indices, episode_id, outcome)
        trajectories.append(trajectory)
    
    return trajectories

