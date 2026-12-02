
# Datasets

This project uses PubMedQA and SciFact to study biomedical question answering, statistical evidence normalization, and claim verification.

## PubMedQA

PubMedQA is a biomedical question answering dataset based on research abstracts. This project uses the labeled subset of 1,000 questions.

| Label | Count |
|---|---:|
| Yes | 552 |
| No | 338 |
| Maybe | 110 |
| Total | 1,000 |

- Repository: https://github.com/pubmedqa/pubmedqa
- Paper: https://aclanthology.org/D19-1259/

The original dataset is stored in `raw/ori_pqal.json`. Each record contains a PubMed ID, a question, abstract passages, section labels, and a reference answer.

The `LONG_ANSWER` field is excluded from the model inputs to avoid leakage from the study conclusions.

### Dataset Splits

| Split | Studies |
|---|---:|
| Pilot | 30 |
| Development | 300 |
| Held-out | 670 |

Additional splits used for the QA and claim verification experiments:

| Split | Studies |
|---|---:|
| QA training | 240 |
| QA calibration | 60 |
| Claim verification sample | 60 |
| QA evaluation | 610 |

The pilot, development, and held-out sets do not overlap. The QA evaluation set excludes the 60 studies sampled for claim verification, of which 59 were retained in the original benchmark.

All split files are stored in `splits/`.

## SciFact

SciFact is used to evaluate how well the methods developed using PubMedQA transfer to another scientific claim verification dataset.

- Repository: https://github.com/allenai/scifact
- Paper: https://aclanthology.org/2020.emnlp-main.609/

| Component | Count |
|---|---:|
| Scientific abstracts | 5,183 |
| Training claims | 809 |
| Development claims | 300 |
| Annotated claim-document pairs used | 773 |

The SciFact training and development partitions are used for evaluation only. Neither partition is used to train our models or fit the CC-SEN evidence selector.

The full-abstract CC-SEN experiment uses 629 claim-document pairs. The remaining 144 were excluded because at least one input representation exceeded the model token limit.

## Folder Structure

```text
data/
├── raw/
│   ├── ori_pqal.json
│   └── scifact/
│       ├── corpus.jsonl
│       ├── claims_train.jsonl
│       ├── claims_dev.jsonl
│       └── source_manifest.csv
├── processed/
├── annotations/
├── splits/
└── README.md
```

- `raw/`: Original downloaded datasets.
- `processed/`: Data prepared for model evaluation.
- `annotations/`: Claim verification benchmarks, counterfactual examples, and statistical evidence annotations.
- `splits/`: PubMed IDs used to reproduce the experimental partitions.

## Downloading the Data

From the root of the repository, run:

```bash
python scripts/download_data.py
```

The script downloads missing datasets and existing files are verified without being overwritten.

### Data Integrity

PubMedQA SHA-256:

```text
8b3276be8942ebbd77f3ddcda12c1749bf0e490045a736fd8438ee40cf37a41d
```

SciFact checksums are stored in `raw/scifact/source_manifest.csv`.

## Limitations

- The PubMedQA evaluation data was examined during earlier exploratory experiments and is not a completely untouched test set.
- Some statistical expressions are not covered by the current normalization rules.
- The SciFact full-abstract evaluation excludes inputs that exceed the model token limit.

## Licensing

PubMedQA and SciFact remain subject to their original licenses and attribution requirements. See their respective repositories for licensing information.

The datasets and additional annotations are used for research purposes.
