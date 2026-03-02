"""Pre-encode all Habitat3 episodes to latent space."""

import argparse
import numpy as np
from pathlib import Path
import h5py
from tqdm import tqdm

from src.data import load_hab3_episodes
from src.perception import VJEPA2Encoder


def encode_episodes(
    split: str = "train",
    output_path: Path = Path("data/latent_episodes.h5"),
    device: str = "cuda",
    model_name: str = "vit_giant",
):
    """
    Pre-encode all episodes to latent space.
    
    Args:
        split: Dataset split
        output_path: Path to save encoded episodes
        device: Device for encoding
        model_name: V-JEPA2 model name
    """
    print(f"Loading episodes from split: {split}")
    episodes = load_hab3_episodes(split=split)
    print(f"Loaded {len(episodes)} episodes")
    
    print("Initializing encoder...")
    encoder = VJEPA2Encoder(model_name=model_name, device=device)
    latent_dim = encoder.embed_dim
    print(f"Encoder dimension: {latent_dim}")
    
    # Create output directory
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Encode and save
    print("Encoding episodes...")
    with h5py.File(output_path, "w") as f:
        f.attrs["latent_dim"] = latent_dim
        f.attrs["num_episodes"] = len(episodes)
        
        for i, episode in enumerate(tqdm(episodes)):
            observations = episode["observations"]
            actions = episode["actions"]
            episode_id = episode["episode_id"]
            outcome = episode.get("outcome", None)
            
            # Encode observations
            latent_states = []
            for obs in observations:
                if isinstance(obs, np.ndarray):
                    obs = obs.astype(np.float32)
                z = encoder.encode_frame(obs)
                latent_states.append(z.cpu().numpy())
            
            latent_states = np.array(latent_states)
            
            # Save to HDF5
            grp = f.create_group(f"episode_{i}")
            grp.create_dataset("latent_states", data=latent_states)
            grp.create_dataset("actions", data=np.array(actions))
            grp.attrs["episode_id"] = episode_id
            if outcome is not None:
                grp.attrs["outcome"] = outcome
    
    print(f"Saved encoded episodes to {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", type=str, default="train")
    parser.add_argument("--output_path", type=str, default="data/latent_episodes.h5")
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--model_name", type=str, default="vit_giant")
    args = parser.parse_args()
    
    encode_episodes(
        split=args.split,
        output_path=Path(args.output_path),
        device=args.device,
        model_name=args.model_name,
    )

