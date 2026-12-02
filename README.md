# Statistical Evidence Reasoning in Biomedical NLP

This research project investigates how statistical evidence interpretation,
evidence retrieval, and confidence-aware inference influence the reliability
of natural language processing (NLP) models in biomedical literature.

The project introduces Claim-Conditioned Statistical Evidence Normalization
(CC-SEN), an approach that selectively annotates statistical expressions
in claim-relevant evidence rather than normalizing all available evidence.

## Research Objectives

- Evaluate statistical evidence interpretation in pretrained NLI models.
- Investigate the effect of statistical annotation placement.
- Examine model robustness under incomplete, noisy, and mismatched evidence.
- Evaluate annotation dependence and numerical counterfactual behavior.
- Investigate confidence estimation and selective prediction.
- Develop an integrated confidence-aware biomedical triage prototype.

## Research Manuscript

**Annotating the Right Evidence: Claim-Conditioned Statistical Annotation
for Biomedical NLI**

Prepared for submission to the EACL 2027 Student Research Workshop.

## Methodology

The project uses PubMedQA and SciFact to evaluate statistical evidence
reasoning through controlled experiments.

The main components include:

- TF-IDF and BM25 evidence retrieval
- Rule-based Statistical Evidence Normalization (SEN)
- Claim-Conditioned Statistical Evidence Normalization (CC-SEN)
- Pretrained DeBERTa and PubMedBERT NLI classifiers
- Logistic regression for question answering and confidence estimation
- Paired study-level bootstrap analysis
- Independent human validation
- Confidence-aware acceptance and deferral policies


## Repository Structure

| Directory | Description |
|---|---|
| `data/` | Datasets, study partitions, benchmark annotations, and processed data |
| `notebooks/` | Research development and experimental evaluation |
| `src/` | Reusable Python modules and integrated triage agent |
| `results/` | Experimental tables, figures, predictions, and trained classifiers |
| `scripts/` | Dataset acquisition utilities |
| `tests/` | Unit tests for core functionality |

Additional documentation is provided within the individual directories.

## Installation

Python version used: 3.12.13

Install the required dependencies from the repository root:

```bash
python -m pip install -r requirements.txt
```

Download the required datasets:

```bash
python scripts/download_data.py
```

## Reproducing Experiments

The research notebooks are numbered according to the experimental
workflow. Run them from the `notebooks/` directory to preserve
relative file paths.

Notebooks 08, 11, and 12 contain the primary experiments and validation
results reported in the manuscript. Notebook 13 demonstrates the
integrated biomedical triage agent.

## Testing

Run the unit tests from the repository root:

```bash
python -m unittest discover -s tests
```

## Research Team

**Student Researcher:** Mehrshad Bagherebadian

**Faculty Advisor:** Dr. Mohammad M. Ghassemi

Department of Computer Science and Engineering  
Michigan State University

Fall 2026