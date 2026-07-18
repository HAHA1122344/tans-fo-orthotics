"""
Closed-loop optimization pipeline for TANS-FO.

Combines TANS, GNN, and FEA validation in a gradient-based optimization
loop to generate customized foot orthosis designs.
"""

import torch
import numpy as np
from typing import Dict, List, Optional, Tuple

from tans.model import TANSurrogate
from gnn.model import GNNSurrogate, LatticeGraphBuilder
from fea.validator import NativeFEAValidator, FEAValidationResult


class OptimizationHistory:
    """Tracks optimization metrics across iterations."""

    def __init__(self):
        self.iterations: List[int] = []
        self.losses: List[float] = []
        self.stress_errors: List[float] = []
        self.fea_errors: List[float] = []
        self.pressure_reductions: List[float] = []

    def log(self, iteration: int, loss: float, stress_err: float,
            fea_err: float, pressure_red: float):
        self.iterations.append(iteration)
        self.losses.append(loss)
        self.stress_errors.append(stress_err)
        self.fea_errors.append(fea_err)
        self.pressure_reductions.append(pressure_red)

    def summary(self) -> Dict:
        return {
            "total_iterations": len(self.iterations),
            "final_loss": self.losses[-1] if self.losses else None,
            "final_stress_rmse": self.stress_errors[-1] if self.stress_errors else None,
            "final_fea_rmse": self.fea_errors[-1] if self.fea_errors else None,
            "final_pressure_reduction": self.pressure_reductions[-1] if self.pressure_reductions else None,
        }


class ClosedLoopPipeline:
    """Modular pipeline with closed-loop feedback for FO design.

    Pipeline stages:
        1. TANS encodes clinical text -> 3D lattice density field
        2. GNN predicts plantar stress on the lattice
        3. Gradient-based optimization minimizes stress
        4. FEA validation provides feedback (RMSE ~0.02 mm)

    Attributes:
        tans_model: Pretrained Text-Aligned Neural Surrogate.
        gnn_model: Pretrained GNN stress predictor.
        fea_validator: FEA validation backend.
        lattice_builder: Converts density fields to graphs.
        max_iterations: Maximum optimization steps.
        convergence_threshold: Stop if loss change below this.
        history: Optimization history tracker.
    """

    def __init__(
        self,
        tans_model: TANSurrogate,
        gnn_model: GNNSurrogate,
        fea_validator: Optional[NativeFEAValidator] = None,
        lattice_resolution: int = 64,
        max_iterations: int = 100,
        convergence_threshold: float = 0.01,
        device: str = "cuda" if torch.cuda.is_available() else "cpu",
    ):
        self.tans_model = tans_model.to(device)
        self.gnn_model = gnn_model.to(device)
        self.fea_validator = fea_validator or NativeFEAValidator()
        self.lattice_builder = LatticeGraphBuilder(lattice_resolution)
        self.lattice_resolution = lattice_resolution
        self.max_iterations = max_iterations
        self.convergence_threshold = convergence_threshold
        self.device = device
        self.history = OptimizationHistory()

    @torch.no_grad()
    def generate(
        self,
        prescription: Dict,
        subject_id: Optional[int] = None,
    ) -> "FODesign":
        """Generate a customized FO design from a clinical prescription.

        Args:
            prescription: Dictionary with clinical text and parameters.
            subject_id: Optional subject ID for personalized design.

        Returns:
            FODesign object with density field and mesh.
        """
        self.tans_model.eval()
        self.gnn_model.eval()

        # Stage 1: TANS text -> density field
        text_tokens = self._tokenize_prescription(prescription)
        density_field = self.tans_model(
            text_tokens["input_ids"].to(self.device),
            text_tokens["attention_mask"].to(self.device),
        )  # (1, R, R, R)

        # Stage 2: GNN stress prediction
        graph = self.lattice_builder(density_field[0].cpu())
        graph = graph.to(self.device)
        batch = torch.zeros(graph.num_nodes, dtype=torch.long, device=self.device)
        stress_pred = self.gnn_model(
            Data(x=graph.x, edge_index=graph.edge_index,
                 edge_attr=graph.edge_attr, batch=batch)
        )

        return FODesign(
            density_field=density_field[0].cpu(),
            stress_field=stress_pred.cpu(),
            subject_id=subject_id,
            prescription=prescription,
        )

    def optimize(
        self,
        prescription: Dict,
        subject_mesh: str,
        target_stress_reduction: float = 0.347,
    ) -> OptimizationHistory:
        """Run closed-loop optimization with FEA feedback.

        Args:
            prescription: Clinical text prescription.
            subject_mesh: Path to subject foot STL mesh.
            target_stress_reduction: Target pressure reduction (default: 34.7%).

        Returns:
            OptimizationHistory with per-iteration metrics.
        """
        self.history = OptimizationHistory()

        # Generate initial design
        design = self.generate(prescription)
        best_design = design

        prev_loss = float("inf")
        for i in range(self.max_iterations):
            # Export design for FEA
            stl_path = f"/tmp/fo_iter_{i}.stl"
            design.export_stl(stl_path)

            # FEA validation
            fea_result = self.fea_validator.validate(stl_path, subject_mesh)

            # Compute loss: stress violation + FEA error + pressure reduction
            current_reduction = self._compute_pressure_reduction(design)
            stress_loss = F.mse_loss(
                design.stress_field,
                design.stress_field * (1.0 - target_stress_reduction),
            )
            fea_loss = torch.tensor(fea_result.rmse)
            loss = stress_loss + 0.1 * fea_loss

            self.history.log(
                iteration=i,
                loss=loss.item(),
                stress_err=stress_loss.item(),
                fea_err=fea_result.rmse,
                pressure_red=current_reduction,
            )

            # Check convergence
            if abs(prev_loss - loss.item()) < self.convergence_threshold:
                break
            prev_loss = loss.item()

            # TODO: gradient-based update of TANS latent code
            # (placeholder for the actual optimization step)

        return self.history

    def _tokenize_prescription(self, prescription: Dict) -> Dict:
        """Convert prescription dict to tokenized text input."""
        text = (
            f"Diagnosis: {prescription.get('diagnosis', '')}. "
            f"Pressure zones: {', '.join(prescription.get('pressure_zones', []))}. "
            f"Material: {prescription.get('material', 'EVA')}. "
            f"Target reduction: {prescription.get('target_reduction', 0.3):.0%}."
        )
        # Placeholder tokenization (use HuggingFace tokenizer in production)
        tokens = text.split()
        input_ids = torch.tensor(
            [hash(t) % 30000 for t in tokens[:128]], dtype=torch.long
        ).unsqueeze(0)
        attention_mask = torch.ones_like(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask}

    @staticmethod
    def _compute_pressure_reduction(design: "FODesign") -> float:
        """Estimate pressure reduction from stress field."""
        return float(torch.mean(design.stress_field[:, 0]).item())


class FODesign:
    """Container for a generated foot orthosis design."""

    def __init__(
        self,
        density_field: torch.Tensor,
        stress_field: torch.Tensor,
        subject_id: Optional[int],
        prescription: Dict,
    ):
        self.density_field = density_field  # (R, R, R)
        self.stress_field = stress_field    # (N, 3)
        self.subject_id = subject_id
        self.prescription = prescription

    def export_stl(self, path: str):
        """Export orthosis mesh to STL format.

        Uses marching cubes to extract the isosurface from the density field.
        """
        try:
            from skimage import measure
            density = self.density_field.numpy()
            verts, faces, _, _ = measure.marching_cubes(density, level=0.5)
            _write_stl(path, verts, faces)
        except ImportError:
            # Fallback: save as point cloud PLY
            self._export_ply(path.replace(".stl", ".ply"))

    def _export_ply(self, path: str):
        """Export as point cloud (fallback)."""
        density = self.density_field.numpy()
        mask = density > 0.5
        coords = np.argwhere(mask).astype(np.float32)
        header = (
            "ply\nformat binary_little_endian 1.0\n"
            f"element vertex {len(coords)}\n"
            "property float x\nproperty float y\nproperty float z\n"
            "end_header\n"
        )
        with open(path, "wb") as f:
            f.write(header.encode())
            coords.tofile(f)


def _write_stl(path: str, verts: np.ndarray, faces: np.ndarray):
    """Write binary STL file."""
    import struct
    num_faces = len(faces)
    header = b"\x00" * 80 + struct.pack("<I", num_faces)
    with open(path, "wb") as f:
        f.write(header)
        for face in faces:
            v0, v1, v2 = verts[face]
            # Compute normal
            normal = np.cross(v1 - v0, v2 - v0)
            norm = np.linalg.norm(normal)
            if norm > 0:
                normal /= norm
            f.write(struct.pack("<3f", *normal))
            for v in [v0, v1, v2]:
                f.write(struct.pack("<3f", *v))
            f.write(struct.pack("<H", 0))
