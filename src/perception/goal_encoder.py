"""Goal encoder with projection layers to common latent space."""

import sys
from pathlib import Path
from typing import Union, Optional

import torch
import torch.nn as nn

# Add vjepa2 to path for imports
vjepa2_path = Path(__file__).parent.parent.parent / "vjepa2"
sys.path.insert(0, str(vjepa2_path))

try:
    import clip
except ImportError:
    clip = None

from .encoder import VJEPA2Encoder


class GoalEncoder(nn.Module):
    """Encode goals from different modalities to common V-JEPA2 latent space."""
    
    def __init__(
        self,
        latent_dim: int,
        clip_model_name: str = "ViT-B/32",
        category_vocab_size: Optional[int] = None,
        category_embed_dim: int = 128,
    ):
        """
        Initialize goal encoder with projection layers.
        
        Args:
            latent_dim: Target latent dimension D (V-JEPA2 embedding dimension)
            clip_model_name: CLIP model name for text encoding
            category_vocab_size: Number of object categories (if using category goals)
            category_embed_dim: Embedding dimension for categories
        """
        super().__init__()
        self.latent_dim = latent_dim
        
        # CLIP text encoder (frozen)
        self.clip_model = None
        self.clip_dim = None
        if clip is not None:
            try:
                self.clip_model, _ = clip.load(clip_model_name, device="cpu")
                self.clip_dim = self.clip_model.text_projection.shape[1]  # Usually 512
                # Freeze CLIP
                for param in self.clip_model.parameters():
                    param.requires_grad = False
            except Exception as e:
                print(f"Warning: Could not load CLIP model: {e}")
                self.clip_dim = 512  # Default CLIP dimension
        
        # Projection layers
        if self.clip_dim is not None:
            self.clip_projection = nn.Linear(self.clip_dim, latent_dim)
        else:
            self.clip_projection = None
        
        # Category embeddings (if needed)
        self.category_embedding = None
        self.category_projection = None
        if category_vocab_size is not None:
            self.category_embedding = nn.Embedding(category_vocab_size, category_embed_dim)
            self.category_projection = nn.Linear(category_embed_dim, latent_dim)
        
        # V-JEPA2 encoder for image goals (will be initialized separately)
        self.vjepa2_encoder = None
        
        # Optional refinement projection for V-JEPA2 goals (identity by default)
        self.vjepa2_refinement = nn.Identity()  # Can be changed to Linear(D, D) if needed
    
    def set_vjepa2_encoder(self, vjepa2_encoder: VJEPA2Encoder):
        """Set the V-JEPA2 encoder for image goal encoding."""
        self.vjepa2_encoder = vjepa2_encoder
        # Optional: create learned refinement
        if self.vjepa2_encoder.embed_dim == self.latent_dim:
            self.vjepa2_refinement = nn.Identity()
        else:
            self.vjepa2_refinement = nn.Linear(self.vjepa2_encoder.embed_dim, self.latent_dim)
    
    def encode_text_goal(self, text_query: Union[str, list]) -> torch.Tensor:
        """
        Encode text query to goal embedding.
        
        Args:
            text_query: Text string or list of strings
        
        Returns:
            Goal embedding z_g: (B, D)
        """
        if self.clip_model is None or self.clip_projection is None:
            raise ValueError("CLIP model not available. Install openai-clip or set clip_model_name=None")
        
        if isinstance(text_query, str):
            text_query = [text_query]
        
        # Tokenize and encode with CLIP
        with torch.no_grad():
            text_tokens = clip.tokenize(text_query).to(next(self.clip_model.parameters()).device)
            text_features = self.clip_model.encode_text(text_tokens)  # (B, clip_dim)
        
        # Project to V-JEPA2 latent space
        z_g = self.clip_projection(text_features)  # (B, D)
        
        return z_g
    
    def encode_image_goal(self, reference_image: torch.Tensor) -> torch.Tensor:
        """
        Encode reference image to goal embedding.
        
        Args:
            reference_image: RGB image (H, W, 3) or (B, H, W, 3) or (B, C, H, W)
        
        Returns:
            Goal embedding z_g: (B, D)
        """
        if self.vjepa2_encoder is None:
            raise ValueError("V-JEPA2 encoder not set. Call set_vjepa2_encoder() first.")
        
        # Encode with V-JEPA2
        z_g = self.vjepa2_encoder.encode_frame(reference_image)  # (B, D) or (D,)
        
        if z_g.ndim == 1:
            z_g = z_g.unsqueeze(0)  # (1, D)
        
        # Apply optional refinement
        z_g = self.vjepa2_refinement(z_g)  # (B, D)
        
        return z_g
    
    def encode_category_goal(self, category_id: Union[int, torch.Tensor]) -> torch.Tensor:
        """
        Encode object category to goal embedding.
        
        Args:
            category_id: Category index or tensor of indices
        
        Returns:
            Goal embedding z_g: (B, D)
        """
        if self.category_embedding is None:
            raise ValueError("Category embedding not initialized. Set category_vocab_size in __init__")
        
        if isinstance(category_id, int):
            category_id = torch.tensor([category_id])
        elif not isinstance(category_id, torch.Tensor):
            category_id = torch.tensor(category_id)
        
        # Get category embedding
        cat_emb = self.category_embedding(category_id)  # (B, category_embed_dim)
        
        # Project to V-JEPA2 latent space
        z_g = self.category_projection(cat_emb)  # (B, D)
        
        return z_g
    
    def forward(self, goal_input: torch.Tensor, goal_type: str = "image") -> torch.Tensor:
        """
        Forward pass for goal encoding.
        
        Args:
            goal_input: Goal input (text, image, or category)
            goal_type: One of 'text', 'image', 'category'
        
        Returns:
            Goal embedding z_g: (B, D)
        """
        if goal_type == "text":
            return self.encode_text_goal(goal_input)
        elif goal_type == "image":
            return self.encode_image_goal(goal_input)
        elif goal_type == "category":
            return self.encode_category_goal(goal_input)
        else:
            raise ValueError(f"Unknown goal_type: {goal_type}. Choose from 'text', 'image', 'category'")

