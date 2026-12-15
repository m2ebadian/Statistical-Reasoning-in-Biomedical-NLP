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
| `revisions/` | Analyses added during revision of the paper |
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
integrated biomedical triage agent. Analyses added during revision are in
`revisions/` (see `revisions/README.md`).

### Where each reported result comes from

| Result in the paper | Source |
|---|---|
| Controlled benchmark accuracy, false support, paired CIs, selector counts (Table 1, Sec. 4.2) | Notebook 12; `results/tables/ccsen_*.csv` |
| Selective prediction (Sec. 4.2, App. C, Figure 2) | Notebook 12; `results/tables/ccsen_risk_bootstrap.csv`, `results/figures/ccsen_risk_coverage_combined.pdf` |
| Human validation of the benchmark | Notebook 11; `results/tables/ccsen_human_validation_summary.csv` |
| Annotation dependence (Table 2, Sec. 4.3, SEN V2 in App. A) | Notebook 08; `results/tables/annotation_dependence_*.csv` |
| SciFact external evaluation (Sec. 4.4) | Notebook 12; `results/tables/ccsen_scifact_*.csv`; `revisions/rev5_scifact/` |
| Agreement groups, paraphrased claims, lexical overlap, reversal transitions | `revisions/` |
| Model checkpoints and revisions (App. B) | `results/tables/nli_model_revisions.csv` |

The evaluation studies were sampled from the held-out split
(`data/splits/claim_test_sample.csv`: 60 sampled, 59 retained). Because an
earlier SEN version had been evaluated on them, the paper treats them as a
reused evaluation set rather than an untouched test set (see the paper's
Appendix A).

## Testing

Run the unit tests from the repository root:

```bash
python -m unittest discover -s tests
```

## Data Licenses

PubMedQA is distributed under the MIT License and SciFact under CC BY-NC 2.0.
Files in this repository derived from these datasets (study passages, claims,
and predictions) remain subject to the original dataset licenses and are
shared for non-commercial research use.

## Research Team

**Student Researcher:** Mehrshad Bagherebadian

**Faculty Advisor:** Dr. Mohammad M. Ghassemi

Department of Computer Science and Engineering  
Michigan State University

Fall 2026