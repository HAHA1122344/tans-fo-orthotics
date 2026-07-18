# TANS-FO: Closed-Loop Generative Design of Customized Foot Orthoses

A modular pipeline with closed-loop feedback for generative design of customized foot orthoses (FOs) via Semantic-Physics Alignment.

## Overview

This repository implements the TANS-FO pipeline described in:

> "A Research Prototype for Closed-Loop Generative Design of Customized Foot Orthoses via Semantic-Physics Alignment"

### Pipeline Architecture

```
Clinical Text Prescription
         |
         v
  [TANS] Text-Aligned Neural Surrogate
  (Cross-Attention Transformer)
         |
         v
  Lattice Density Field (3D)
         |
         v
  [GNN] Plantar Stress Surrogate
  (Graph Neural Network)
         |
         v
  Closed-Loop Optimization
  (Gradient-based + FEA Validation)
         |
         v
  Customized FO Design (STL)
```

### Key Results (on Male 18-40 cohort, n=12)

| Metric | Value |
|--------|-------|
| Abaqus reference fit (R²) | 0.94 |
| Peak plantar pressure reduction | 34.7% |
| FEA error (RMSE) | 0.02 mm |
| Test subjects | 5,230 (PicoFoot-5K) |
| Anatomical parameters | 30+ |

## Installation

```bash
git clone https://github.com/doucetbenton/tans-fo-orthotics.git
cd tans-fo-orthotics
pip install -r requirements.txt
```

## Requirements

- Python >= 3.9
- PyTorch >= 2.0
- PyG (PyTorch Geometric) >= 2.3
- numpy, scipy, trimesh, open3d

## Quick Start

```python
from tans import TANSurrogate
from gnn import GNNSurrogate
from pipeline import ClosedLoopPipeline

# Load clinical text prescription
prescription = {
    "diagnosis": "plantar fasciitis",
    "pressure_zones": ["forefoot_medial", "heel"],
    "material": "EVA_medium",
    "target_reduction": 0.30
}

# Initialize pipeline
pipeline = ClosedLoopPipeline(
    tans_model=TANSurrogate.from_pretrained("weights/tans_base.pt"),
    gnn_model=GNNSurrogate.from_pretrained("weights/gnn_stress.pt"),
    device="cuda"
)

# Generate customized FO design
fo_design = pipeline.generate(prescription, subject_id=1234)
fo_design.export_stl("output/fo_design.stl")
```

## Module Descriptions

### TANS (Text-Aligned Neural Surrogate)

Projects clinical-text embeddings onto a continuous 3D lattice-density field using cross-attention.

```python
from tans import TANSurrogate

model = TANSurrogate(
    text_encoder="PubMedBERT",
    lattice_resolution=64,
    cross_attention_heads=8,
    latent_dim=512
)

# Forward pass: text -> lattice density field
density_field = model(prescription_text)
```

### GNN Surrogate

Graph Neural Network for real-time plantar stress prediction.

```python
from gnn import GNNSurrogate, build_lattice_graph

model = GNNSurrogate(
    node_features=32,
    edge_features=16,
    gnn_layers=6,
    hidden_dim=256
)

# Build graph from lattice density field
graph = build_lattice_graph(density_field)

# Predict plantar stress distribution
stress_field = model(graph)
```

### Closed-Loop Pipeline

Gradient-based optimization with FEA validation feedback.

```python
from pipeline import ClosedLoopPipeline

pipeline = ClosedLoopPipeline(
    max_iterations=100,
    fea_validator="abaqus",  # or "native_fea"
    convergence_threshold=0.01
)

history = pipeline.optimize(
    prescription=prescription,
    subject_mesh="data/subject_1234.stl",
    target_stress_reduction=0.347
)
```

## Dataset

### PicoFoot-5K

The PicoFoot-5K anthropometric dataset is available at:
https://www.kaggle.com/datasets/doucetbenton/picofoot-5k

- **5,230 subjects** with full foot scans
- **30+ anatomical parameters** per subject
- Demographic annotations (age, sex, BMI, activity level)
- Paired pressure measurements

## FEA Validation

The pipeline includes a native FEA validator (FEniCS-based) for environments without Abaqus:

```python
from fea import NativeFEAValidator

validator = NativeFEAValidator(
    material_model="neo_hookean",
    boundary_conditions="quasi_static",
    mesh_resolution=1.0  # mm
)

error = validator.validate(
    design_mesh="output/fo_design.stl",
    reference_mesh="data/abaqus_reference.stl"
)
print(f"RMSE: {error.rmse:.4f} mm")  # Expected: ~0.02 mm
```

## Citation

```bibtex
@article{tansfo2025,
  title={A Research Prototype for Closed-Loop Generative Design of
         Customized Foot Orthoses via Semantic-Physics Alignment},
  author={Wang, Rui and Min, Byungwon and Liu, Suxing},
  journal={Submitted to MDPI},
  year={2026},
  note={Data available at https://github.com/doucetbenton/tans-fo-orthotics}
}
```

## License

MIT License

## Contact

Benton Doucet - bentondoucet@gmail.com
