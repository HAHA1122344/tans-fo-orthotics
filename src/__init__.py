# TANS-FO Orthotics

Closed-loop generative design pipeline for customized foot orthoses.

## Installation

```bash
pip install -e .
```

## Usage

```python
from pipeline import ClosedLoopPipeline
from tans import TANSurrogate
from gnn import GNNSurrogate

pipeline = ClosedLoopPipeline(
    tans_model=TANSurrogate(),
    gnn_model=GNNSurrogate()
)

design = pipeline.generate(prescription)
design.export_stl("output/fo_design.stl")
```

## Citation

Wang, R.; Min, B.; Liu, S. A Research Prototype for Closed-Loop
Generative Design of Customized Foot Orthoses via Semantic-Physics Alignment.
*Submitted to MDPI*, 2026.
