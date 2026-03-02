"""V-JEPA2 encoder wrapper with AttentionPool."""

import sys
from pathlib import Path
from typing import Union, Tuple

import torch
import torch.nn as nn

# Add vjepa2 to path for imports
vjepa2_path = Path(__file__).parent.parent.parent / "vjepa2"
sys.path.insert(0, str(vjepa2_path))

from src.hub.backbones import (
    vjepa2_vit_large,
    vjepa2_vit_huge,
    vjepa2_vit_giant,
    vjepa2_vit_giant_384,
)
from src.models.attentive_pooler import AttentivePooler
from .transforms import build_vjepa2_transform


def load_vjepa2_encoder(
    model_name: str = "vit_giant",
    pretrained: bool = True,
    device: str = "cuda",
    img_size: int = 256,
) -> Tuple[nn.Module, nn.Module, nn.Module]:
    """
    Load frozen V-JEPA2 encoder with AttentionPool.
    
    Args:
        model_name: One of 'vit_large', 'vit_huge', 'vit_giant', 'vit_giant_384'
        pretrained: Whether to load pretrained weights
        device: Device to load model on
        img_size: Input image size
    
    Returns:
        Tuple of (encoder, pooler, transform)
    """
    # Load encoder and predictor (we only use encoder)
    model_loaders = {
        "vit_large": vjepa2_vit_large,
        "vit_huge": vjepa2_vit_huge,
        "vit_giant": vjepa2_vit_giant,
        "vit_giant_384": vjepa2_vit_giant_384,
    }
    
    if model_name not in model_loaders:
        raise ValueError(f"Unknown model_name: {model_name}. Choose from {list(model_loaders.keys())}")
    
    encoder, _ = model_loaders[model_name](pretrained=pretrained, img_size=img_size)
    
    # Freeze encoder parameters
    for param in encoder.parameters():
        param.requires_grad = False
    encoder.eval()
    
    # Get embedding dimension
    embed_dim = encoder.embed_dim
    
    # Initialize AttentionPooler
    pooler = AttentivePooler(
        num_queries=1,
        embed_dim=embed_dim,
        num_heads=12,  # Default, can be configured
        mlp_ratio=4.0,
        depth=1,
        complete_block=True,
    )
    
    # Move to device
    encoder = encoder.to(device)
    pooler = pooler.to(device)
    pooler.eval()  # Set to eval mode
    
    # Build transform
    transform = build_vjepa2_transform(img_size=img_size)
    
    return encoder, pooler, transform


class VJEPA2Encoder:
    """Wrapper for V-JEPA2 encoder with AttentionPool."""
    
    def __init__(
        self,
        model_name: str = "vit_giant",
        pretrained: bool = True,
        device: str = "cuda",
        img_size: int = 256,
    ):
        """
        Initialize V-JEPA2 encoder.
        
        Args:
            model_name: V-JEPA2 model variant
            pretrained: Load pretrained weights
            device: Device to run on
            img_size: Input image size
        """
        self.device = device
        self.encoder, self.pooler, self.transform = load_vjepa2_encoder(
            model_name=model_name,
            pretrained=pretrained,
            device=device,
            img_size=img_size,
        )
        self.embed_dim = self.encoder.embed_dim
    
    def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
        """
        Encode a single RGB frame to latent vector.
        
        Args:
            frame: RGB frame (H, W, 3) or (3, H, W) or (1, 3, H, W)
        
        Returns:
            Latent vector z_t: (1, D) or (D,)
        """
        # Handle different input formats
        if frame.ndim == 3:
            if frame.shape[0] == 3:  # (C, H, W)
                frame = frame.unsqueeze(0)  # (1, C, H, W)
            else:  # (H, W, C)
                frame = frame.permute(2, 0, 1).unsqueeze(0)  # (1, C, H, W)
        elif frame.ndim == 2:
            raise ValueError("Frame must be 3D (H, W, C) or 4D (B, C, H, W)")
        
        # Apply transform (expects (T, C, H, W) or (C, T, H, W))
        # Transform expects video format, so add temporal dimension
        if frame.shape[1] == 3:  # (B, C, H, W)
            frame = frame.unsqueeze(2)  # (B, C, 1, H, W) for video format
        frame = frame.squeeze(0)  # Remove batch dim for transform: (C, T, H, W)
        
        # Apply transform
        frame = self.transform(frame)  # (C, T, H, W)
        frame = frame.unsqueeze(0).to(self.device)  # (1, C, T, H, W)
        
        # Rearrange to (B, C, T, H, W) format expected by encoder
        with torch.no_grad():
            # Encoder expects (B, C, T, H, W)
            patch_tokens = self.encoder(frame)  # (B, N_patches, D)
            
            # Pool using AttentionPool
            z_t = self.pooler(patch_tokens)  # (B, 1, D)
            z_t = z_t.squeeze(1)  # (B, D)
        
        return z_t
    
    def encode_video_clip(self, clip: torch.Tensor) -> torch.Tensor:
        """
        Encode a video clip to latent vector.
        
        Args:
            clip: Video clip (T, H, W, 3) or (B, T, H, W, 3) or (B, C, T, H, W)
        
        Returns:
            Latent vector z_t: (B, D)
        """
        # Handle different input formats
        if clip.ndim == 4:  # (T, H, W, C) or (T, C, H, W)
            if clip.shape[-1] == 3:  # (T, H, W, C)
                clip = clip.permute(0, 3, 1, 2)  # (T, C, H, W)
            clip = clip.unsqueeze(0)  # (1, T, C, H, W)
        elif clip.ndim == 5:
            if clip.shape[-1] == 3:  # (B, T, H, W, C)
                clip = clip.permute(0, 1, 4, 2, 3)  # (B, T, C, H, W)
            # Convert (B, T, C, H, W) to (B, C, T, H, W)
            if clip.shape[1] != 3:
                clip = clip.permute(0, 2, 1, 3, 4)  # (B, C, T, H, W)
        
        # Apply transform to each frame or use video transform
        # For now, apply transform frame by frame
        B, C, T, H, W = clip.shape
        clip_list = []
        for b in range(B):
            frame_seq = clip[b]  # (C, T, H, W)
            transformed = self.transform(frame_seq)
            clip_list.append(transformed)
        clip = torch.stack(clip_list, dim=0).to(self.device)  # (B, C, T, H, W)
        
        with torch.no_grad():
            # Encoder expects (B, C, T, H, W)
            patch_tokens = self.encoder(clip)  # (B, N_patches, D)
            
            # Pool using AttentionPool
            z_t = self.pooler(patch_tokens)  # (B, 1, D)
            z_t = z_t.squeeze(1)  # (B, D)
        
        return z_t

