"""Memory embedding function for transforming latent states."""

import torch
import torch.nn as nn


class MemoryEmbedding(nn.Module):
    """
    Memory embedding function: e_m = g(z_m)
    
    Options:
    - Identity: e_m = z_m
    - MLP: e_m = MLP(z_m)
    - Projection: e_m = Linear(z_m) to lower dimension
    """
    
    def __init__(
        self,
        input_dim: int,
        output_dim: Optional[int] = None,
        mode: str = "identity",
        hidden_dim: Optional[int] = None,
    ):
        """
        Initialize memory embedding.
        
        Args:
            input_dim: Input dimension (latent state dim)
            output_dim: Output dimension (if None, same as input_dim)
            mode: 'identity', 'mlp', or 'projection'
            hidden_dim: Hidden dimension for MLP (if mode='mlp')
        """
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim or input_dim
        self.mode = mode
        
        if mode == "identity":
            self.embedding = nn.Identity()
        elif mode == "projection":
            self.embedding = nn.Linear(input_dim, self.output_dim)
        elif mode == "mlp":
            if hidden_dim is None:
                hidden_dim = self.output_dim
            self.embedding = nn.Sequential(
                nn.Linear(input_dim, hidden_dim),
                nn.GELU(),
                nn.Linear(hidden_dim, self.output_dim),
            )
        else:
            raise ValueError(f"Unknown mode: {mode}. Choose from 'identity', 'mlp', 'projection'")
    
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """
        Embed latent state.
        
        Args:
            z: Latent state (B, D) or (D,)
        
        Returns:
            Memory embedding e_m: (B, output_dim) or (output_dim,)
        """
        return self.embedding(z)

