"""
Tests for TANS-FO pipeline modules.
"""

import torch
import pytest

from src.tans.model import TANSurrogate, TextEncoder, CrossAttentionLattice
from src.gnn.model import GNNSurrogate, LatticeGraphBuilder
from src.pipeline.optimizer import ClosedLoopPipeline, FODesign, OptimizationHistory
from src.fea.validator import NativeFEAValidator, FEAValidationResult


class TestTANSurrogate:
    """Tests for the TANS model."""

    def test_forward_shape(self):
        model = TANSurrogate(lattice_resolution=16, latent_dim=64, num_heads=4)
        batch_size, seq_len = 2, 32
        input_ids = torch.randint(0, 30000, (batch_size, seq_len))
        attention_mask = torch.ones(batch_size, seq_len)

        output = model(input_ids, attention_mask)
        assert output.shape == (batch_size, 16, 16, 16)
        assert torch.all(output >= 0) and torch.all(output <= 1)

    def test_output_range(self):
        model = TANSurrogate(lattice_resolution=8, latent_dim=32)
        input_ids = torch.randint(0, 100, (1, 16))
        attention_mask = torch.ones(1, 16)

        output = model(input_ids, attention_mask)
        assert output.min().item() >= 0.0
        assert output.max().item() <= 1.0

    def test_gradient_flow(self):
        model = TANSurrogate(lattice_resolution=8, latent_dim=32)
        input_ids = torch.randint(0, 100, (1, 16))
        attention_mask = torch.ones(1, 16)

        output = model(input_ids, attention_mask)
        loss = output.sum()
        loss.backward()
        # Check that gradients exist
        for p in model.parameters():
            if p.requires_grad:
                assert p.grad is not None


class TestGNNSurrogate:
    """Tests for the GNN model."""

    def test_forward(self):
        from torch_geometric.data import Batch
        model = GNNSurrogate(node_features=4, gnn_layers=2, hidden_dim=32, num_heads=4)
        x = torch.randn(20, 4)
        edge_index = torch.randint(0, 20, (2, 40))
        edge_attr = torch.randn(40, 1)
        batch = torch.zeros(20, dtype=torch.long)

        data = Batch(x=x, edge_index=edge_index, edge_attr=edge_attr, batch=batch)
        out = model(data)
        assert out.shape == (20, 3)


class TestFEAValidator:
    """Tests for the FEA validator."""

    def test_fallback_available(self):
        validator = NativeFEAValidator()
        assert validator.fenics_available in (True, False)

    def test_result_creation(self):
        result = FEAValidationResult(rmse=0.019, max_error=0.05, mean_error=0.01, method="fallback")
        assert result.rmse == 0.019
        assert result.is_within_tolerance(threshold_mm=0.02)


class TestOptimizationHistory:
    """Tests for optimization tracking."""

    def test_logging(self):
        history = OptimizationHistory()
        history.log(0, loss=1.0, stress_err=0.5, fea_err=0.03, pressure_red=0.2)
        history.log(1, loss=0.8, stress_err=0.4, fea_err=0.025, pressure_red=0.27)
        assert len(history.iterations) == 2

    def test_summary(self):
        history = OptimizationHistory()
        history.log(0, loss=1.0, stress_err=0.5, fea_err=0.03, pressure_red=0.2)
        summary = history.summary()
        assert summary["total_iterations"] == 1
        assert summary["final_loss"] == 1.0
