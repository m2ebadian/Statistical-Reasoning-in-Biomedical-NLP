# Research Notebooks

This directory contains the experimental development and evaluation
of the biomedical evidence NLP project. The notebooks are
numbered according to the research workflow, from initial data
exploration to the integrated biomedical triage agent.

## Notebook Overview

| Notebook | Description |
|---|---|
| 01 | PubMedQA data exploration and statistical evidence analysis |
| 02 | Evidence retrieval using TF-IDF and BM25 |
| 03 | Biomedical question-answering baselines |
| 04 | Statistical Evidence Normalization (SEN) |
| 05 | Natural language inference evaluation |
| 06 | Confidence estimation and selective prediction |
| 07 | Robustness under complete, reduced, noisy, and mismatched evidence |
| 08 | Counterfactual analysis, annotation dependence, and outcome grounding |
| 09 | Advanced biomedical question answering |
| 10 | External evaluation on SciFact |
| 11 | Independent human validation of the controlled benchmark |
| 12 | Claim-Conditioned Statistical Evidence Normalization (CC-SEN) |
| 13 | Integrated biomedical triage agent |

## Research Manuscript

Notebooks 08, 11, and 12 contain the primary experiments and
validation results reported in the research manuscript. The remaining
notebooks document the broader development process, exploratory
experiments, and system implementation.

## Execution

Install the dependencies listed in the root `requirements.txt`
before running the notebooks. Execute notebooks from this directory
to preserve relative file paths.

Reusable functions are located in `../src/`, while experimental
outputs are stored in `../results/`.