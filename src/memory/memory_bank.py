"""Episodic memory bank for storing and retrieving past experiences."""

from typing import List, Dict, Optional, Tuple
import torch
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class EpisodicMemory:
    """
    Episodic memory bank storing past experience embeddings.
    
    Each entry: (z_m, outcome, metadata)
    """
    
    def __init__(
        self,
        use_faiss: bool = True,
        max_size: Optional[int] = None,
    ):
        """
        Initialize episodic memory bank.
        
        Args:
            use_faiss: Whether to use FAISS for efficient similarity search
            max_size: Maximum number of memories (None = unlimited)
        """
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.max_size = max_size
        
        # Storage
        self.memories: List[Dict] = []
        self.success_indices: List[int] = []
        self.failure_indices: List[int] = []
        
        # FAISS indices (if available)
        self.faiss_success_index = None
        self.faiss_failure_index = None
        self.embed_dim = None
    
    def add_entry(
        self,
        z: torch.Tensor,
        outcome: str,
        metadata: Optional[Dict] = None,
    ):
        """
        Add a memory entry.
        
        Args:
            z: Latent state (D,) or (1, D)
            outcome: 'success', 'failure', or reward value
            metadata: Optional metadata dictionary
        """
        # Handle input shape
        if z.ndim == 2:
            z = z.squeeze(0)  # (D,)
        
        z_np = z.detach().cpu().numpy() if isinstance(z, torch.Tensor) else z
        
        # Set embedding dimension
        if self.embed_dim is None:
            self.embed_dim = z_np.shape[0]
        
        # Create memory entry
        entry = {
            "z_m": z_np,
            "e_m": z_np,  # For now, e_m = z_m (identity embedding)
            "outcome": outcome,
            "metadata": metadata or {},
        }
        
        # Add to storage
        idx = len(self.memories)
        self.memories.append(entry)
        
        # Track by outcome
        if outcome == "success" or (isinstance(outcome, (int, float)) and outcome > 0):
            self.success_indices.append(idx)
        elif outcome == "failure" or (isinstance(outcome, (int, float)) and outcome <= 0):
            self.failure_indices.append(idx)
        
        # Update FAISS indices if enabled
        if self.use_faiss:
            self._update_faiss_indices()
        
        # Enforce max size (FIFO eviction)
        if self.max_size is not None and len(self.memories) > self.max_size:
            self._evict_oldest()
    
    def _update_faiss_indices(self):
        """Update FAISS indices for efficient search."""
        if not FAISS_AVAILABLE:
            return
        
        # Build success index
        if len(self.success_indices) > 0:
            success_embs = np.array([self.memories[i]["e_m"] for i in self.success_indices])
            self.faiss_success_index = faiss.IndexFlatL2(self.embed_dim)
            self.faiss_success_index.add(success_embs.astype("float32"))
        
        # Build failure index
        if len(self.failure_indices) > 0:
            failure_embs = np.array([self.memories[i]["e_m"] for i in self.failure_indices])
            self.faiss_failure_index = faiss.IndexFlatL2(self.embed_dim)
            self.faiss_failure_index.add(failure_embs.astype("float32"))
    
    def _evict_oldest(self):
        """Evict oldest memory entry (FIFO)."""
        if len(self.memories) == 0:
            return
        
        # Remove first entry
        removed_idx = 0
        removed_outcome = self.memories[removed_idx]["outcome"]
        
        # Update indices
        if removed_outcome == "success" or (isinstance(removed_outcome, (int, float)) and removed_outcome > 0):
            self.success_indices = [i - 1 if i > removed_idx else i for i in self.success_indices if i != removed_idx]
        elif removed_outcome == "failure" or (isinstance(removed_outcome, (int, float)) and removed_outcome <= 0):
            self.failure_indices = [i - 1 if i > removed_idx else i for i in self.failure_indices if i != removed_idx]
        
        self.memories.pop(0)
        
        # Rebuild FAISS indices
        if self.use_faiss:
            self._update_faiss_indices()
    
    def get_success_embeddings(self) -> np.ndarray:
        """Get all success memory embeddings."""
        if len(self.success_indices) == 0:
            return np.array([]).reshape(0, self.embed_dim)
        return np.array([self.memories[i]["e_m"] for i in self.success_indices])
    
    def get_failure_embeddings(self) -> np.ndarray:
        """Get all failure memory embeddings."""
        if len(self.failure_indices) == 0:
            return np.array([]).reshape(0, self.embed_dim)
        return np.array([self.memories[i]["e_m"] for i in self.failure_indices])
    
    def get_all_embeddings(self) -> np.ndarray:
        """Get all memory embeddings."""
        if len(self.memories) == 0:
            return np.array([]).reshape(0, self.embed_dim)
        return np.array([m["e_m"] for m in self.memories])
    
    def __len__(self) -> int:
        return len(self.memories)

