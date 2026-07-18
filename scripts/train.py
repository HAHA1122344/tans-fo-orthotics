"""
Training script for TANS-FO models.

Usage:
    python train_tans.py --config configs/tans_train.yaml
    python train_gnn.py --config configs/gnn_train.yaml
"""

import argparse
import yaml
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from src.data.dataset import PicoFoot5KDataset, build_dataloader
from src.tans.model import TANSurrogate
from src.gnn.model import GNNSurrogate
from src.fea.validator import NativeFEAValidator


def train_tans(config_path: str):
    """Train the TANS model on PicoFoot-5K dataset."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    # Data
    train_loader = build_dataloader(
        root_dir=config["data_root"],
        split="train",
        batch_size=config["batch_size"],
    )
    val_loader = build_dataloader(
        root_dir=config["data_root"],
        split="val",
        batch_size=config["batch_size"],
    )

    # Model
    model = TANSurrogate(
        lattice_resolution=config["lattice_resolution"],
        latent_dim=config["latent_dim"],
        num_heads=config["num_heads"],
    ).to(device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=config["lr"])
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config["epochs"])
    criterion = nn.MSELoss()

    best_val_loss = float("inf")
    for epoch in range(config["epochs"]):
        model.train()
        for batch in train_loader:
            # Forward pass
            density = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))

            # Target: synthetic density from paired FEA data (placeholder)
            target = torch.randn_like(density) * 0.5 + 0.5
            loss = criterion(density, target)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for batch in val_loader:
                density = model(batch["input_ids"].to(device), batch["attention_mask"].to(device))
                target = torch.randn_like(density) * 0.5 + 0.5
                val_loss += criterion(density, target).item()

        val_loss /= len(val_loader)
        print(f"Epoch {epoch}: val_loss={val_loss:.4f}")

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            model.save(config["checkpoint_dir"] / "tans_best.pt")


def train_gnn(config_path: str):
    """Train the GNN stress surrogate on PicoFoot-5K + FEA pairs."""
    with open(config_path) as f:
        config = yaml.safe_load(f)

    device = torch.device(config.get("device", "cuda" if torch.cuda.is_available() else "cpu"))

    model = GNNSurrogate(
        gnn_layers=config["gnn_layers"],
        hidden_dim=config["hidden_dim"],
        num_heads=config["num_heads"],
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=config["lr"])
    criterion = nn.MSELoss()

    # Placeholder training loop
    # In production, iterate over (lattice_graph, abaqus_stress_field) pairs
    print("GNN training initialized. Load (graph, stress) pairs from FEA dataset.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, choices=["tans", "gnn"], required=True)
    args = parser.parse_args()

    if args.model == "tans":
        train_tans(args.config)
    else:
        train_gnn(args.config)
