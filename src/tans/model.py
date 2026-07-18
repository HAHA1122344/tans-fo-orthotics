"""
TANS-FO: Text-Aligned Neural Surrogate for Foot Orthosis Design.

This module implements the TANS model that projects clinical text embeddings
onto a continuous 3D lattice-density field using cross-attention transformers.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, Optional, Tuple


class TextEncoder(nn.Module):
    """Encodes clinical text prescriptions into dense embeddings.

    Uses a frozen PubMedBERT backbone with a trainable projection layer
    to map text to the latent space expected by the cross-attention module.
    """

    def __init__(self, latent_dim: int = 512, freeze_backbone: bool = True):
        super().__init__()
        self.latent_dim = latent_dim

        # In production, load pretrained PubMedBERT:
        # from transformers import AutoModel
        # self.backbone = AutoModel.from_pretrained("microsoft/BiomedNLP-PubMedBERT-base-uncased-abstract")
        # Here we use a lightweight placeholder.
        self.backbone = nn.Sequential(
            nn.Embedding(30000, 768),
            nn.TransformerEncoder(
                nn.TransformerEncoderLayer(d_model=768, nhead=8, batch_first=True),
                num_layers=4,
            ),
        )
        self.projection = nn.Linear(768, latent_dim)
        self.freeze_backbone = freeze_backbone

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Encode tokenized text into latent embeddings.

        Args:
            input_ids: Token IDs of shape (B, L).
            attention_mask: Attention mask of shape (B, L).

        Returns:
            Text embeddings of shape (B, latent_dim).
        """
        if self.freeze_backbone:
            with torch.no_grad():
                hidden = self.backbone(input_ids, src_key_padding_mask=~attention_mask.bool())
        else:
            hidden = self.backbone(input_ids, src_key_padding_mask=~attention_mask.bool())
        # Mean pooling over sequence length
        masked = hidden * attention_mask.unsqueeze(-1)
        pooled = masked.sum(dim=1) / attention_mask.sum(dim=1, keepdim=True).clamp(min=1)
        return self.projection(pooled)


class CrossAttentionLattice(nn.Module):
    """Cross-attention module that maps text embeddings to 3D lattice density."""

    def __init__(self, latent_dim: int = 512, lattice_res: int = 64, num_heads: int = 8):
        super().__init__()
        self.latent_dim = latent_dim
        self.lattice_res = lattice_res
        self.num_heads = num_heads

        # Create 3D lattice coordinate queries (learnable)
        self.lattice_coords = nn.Parameter(
            torch.randn(lattice_res ** 3, 3) * 0.1
        )

        self.query_proj = nn.Linear(3, latent_dim)
        self.key_proj = nn.Linear(latent_dim, latent_dim)
        self.value_proj = nn.Linear(latent_dim, latent_dim)

        self.attn_out = nn.Linear(latent_dim, latent_dim)
        self.norm = nn.LayerNorm(latent_dim)
        self.mlp = nn.Sequential(
            nn.Linear(latent_dim, latent_dim * 4),
            nn.GELU(),
            nn.Linear(latent_dim * 4, latent_dim),
        )

    def forward(self, text_emb: torch.Tensor) -> torch.Tensor:
        """Project text embedding to 3D lattice density field.

        Args:
            text_emb: Text embeddings of shape (B, latent_dim).

        Returns:
            Lattice density field of shape (B, lattice_res, lattice_res, lattice_res).
        """
        B = text_emb.shape[0]
        coords = self.lattice_coords.unsqueeze(0).expand(B, -1, -1)  # (B, N, 3)

        queries = self.query_proj(coords)       # (B, N, D)
        keys = self.key_proj(text_emb).unsqueeze(1)  # (B, 1, D)
        values = self.value_proj(text_emb).unsqueeze(1)  # (B, 1, D)

        # Cross-attention: each lattice position attends to the text
        attn_weights = F.softmax(
            (queries @ keys.transpose(-2, -1)) / (self.latent_dim ** 0.5),
            dim=-1,
        )  # (B, N, 1)
        attended = attn_weights @ values  # (B, N, D)
        out = self.attn_out(attended)
        out = self.norm(out + self.mlp(out))

        # Reshape to 3D volume
        density = out.view(B, self.lattice_res, self.lattice_res, self.lattice_res)
        return torch.sigmoid(density)


class TANSurrogate(nn.Module):
    """Text-Aligned Neural Surrogate for foot orthosis design.

    Combines a text encoder with a cross-attention lattice module to
    translate unstructured clinical text prescriptions into 3D
    lattice-density fields representing customized orthosis geometry.

    Reference:
        Wang, R.; Min, B.; Liu, S. A Research Prototype for Closed-Loop
        Generative Design of Customized Foot Orthoses via Semantic-Physics
        Alignment. Submitted to MDPI, 2026.
    """

    def __init__(
        self,
        lattice_resolution: int = 64,
        latent_dim: int = 512,
        num_heads: int = 8,
    ):
        super().__init__()
        self.text_encoder = TextEncoder(latent_dim=latent_dim)
        self.cross_attention_lattice = CrossAttentionLattice(
            latent_dim=latent_dim,
            lattice_res=lattice_resolution,
            num_heads=num_heads,
        )
        self.lattice_resolution = lattice_resolution
        self.latent_dim = latent_dim

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> torch.Tensor:
        """Generate 3D lattice density field from text prescription.

        Args:
            input_ids: Tokenized text of shape (B, L).
            attention_mask: Attention mask of shape (B, L).

        Returns:
            Density field of shape (B, R, R, R) with values in [0, 1].
        """
        text_emb = self.text_encoder(input_ids, attention_mask)
        density_field = self.cross_attention_lattice(text_emb)
        return density_field

    @classmethod
    def from_pretrained(cls, checkpoint_path: str, device: str = "cpu"):
        """Load a pretrained TANS model."""
        model = cls()
        state = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(state["model"])
        model.eval()
        return model

    def save(self, path: str, metadata: Optional[Dict] = None):
        """Save model checkpoint."""
        checkpoint = {
            "model": self.state_dict(),
            "lattice_resolution": self.lattice_resolution,
            "latent_dim": self.latent_dim,
            "metadata": metadata or {},
        }
        torch.save(checkpoint, path)
