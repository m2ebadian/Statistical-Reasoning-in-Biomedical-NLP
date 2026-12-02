# Source Code

This directory contains reusable Python modules developed throughout
the biomedical evidence reasoning project. These modules separate
core functionality from the experimental notebooks and support
the integrated biomedical triage agent.

## Module Overview

| Module | Description |
|---|---|
| `data_loader.py` | Dataset loading and predefined study partitions |
| `retrieval.py` | TF-IDF, BM25, and results-aware evidence retrieval |
| `statistical_normalization.py` | Statistical Evidence Normalization (SEN V1, V2, and V4) |
| `nli.py` | Natural language inference and lexical evidence grounding |
| `confidence.py` | Confidence estimation and risk–coverage analysis |
| `claim_conditioned_normalization.py` | Claim-conditioned evidence selection and statistical annotation |
| `triage_agent.py` | Integrated biomedical question answering, claim verification, and confidence-aware deferral |

## Usage

These modules are imported by the research notebooks to maintain
consistent implementations across experiments and reduce code
duplication.

Unit tests are available in the `../tests/` directory.
Required dependencies are listed in the root `requirements.txt`.