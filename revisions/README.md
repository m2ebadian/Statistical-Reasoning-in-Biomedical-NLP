# Revision analyses

This folder holds the analyses added during revision of the paper. Each
subfolder matches one revision. Every script runs from the **repository
root** and reads only saved files, except `run_rev4.py`, which runs the two
NLI models.

| Revision | What it addresses | Files | Paper |
|---|---|---|---|
| 1 | Status of the 59 evaluation studies and how earlier SEN V2 results relate to the V4 rules and comparisons | `data/splits/`, `data/annotations/heldout_annotations_v1.csv`, `data/annotations/ccsen_benchmark.csv` | Sec. 4.1 (Datasets), App. A (Development chronology), Limitations |
| 2 | CC-SEN versus retrieval followed by SEN (paired difference and CI) | `results/tables/ccsen_bootstrap.csv` (rows `automatic_ccsen` vs `retrieval_sen`), produced by notebook 12 | Sec. 4.2 |
| 3 | Agreement/conflict groups and target-only/distractor-only accuracy within each group | `rev3_agreement/` | Sec. 4.2, App. C (Agreement groups, Table 5) |
| 4 | Independently paraphrased claims | `rev4_paraphrase/` | Sec. 4.2, App. C (Paraphrased claims, Table 7; Lexical overlap) |
| 5 | Why CC-SEN modified only 2 of 73 SciFact pairs | `rev5_scifact/` | Sec. 4.4 |
| 6 | How correct predictions changed under reversed SEN V4 | `rev6_reversal/` | Sec. 4.3, App. C (Reversal transitions, Table 6) |

Table and section numbers refer to the submitted version of the paper.

## Commands

```bash
# Revision 3: agreement groups (writes rev3_agreement/agreement_subgroups.csv)
python revisions/rev3_agreement/agreement_subgroups.py

# Revision 4: analysis of saved predictions (no models)
python revisions/rev4_paraphrase/analyze_rev4.py --repo . \
    --outputs revisions/rev4_paraphrase/outputs \
    --claims revisions/rev4_paraphrase/materials/paraphrased_claims.csv \
    --report revisions/rev4_paraphrase/results

# Revision 4: predetermined 20-study subset
python revisions/rev4_paraphrase/analyze_rev4.py --repo . \
    --outputs revisions/rev4_paraphrase/outputs \
    --claims revisions/rev4_paraphrase/materials/paraphrased_claims.csv \
    --report revisions/rev4_paraphrase/results_subset20 \
    --subset-key revisions/rev4_paraphrase/materials/pair_key.csv

# Annotation-vocabulary overlap (72/74, 165/174, and 0/74 after paraphrasing)
python revisions/rev4_paraphrase/lexical_overlap.py

# Revision 5: SciFact breakdown
python revisions/rev5_scifact/rev5_scifact_breakdown.py

# Revision 6: reversal transitions
python revisions/rev6_reversal/rev6_reversal_transitions.py
```

All confidence intervals use the paired study-level bootstrap from notebook
12 (5,000 resamples, NumPy `default_rng(42)`, 95% percentile intervals).
PubMed IDs are read as strings, because the resampling order depends on how
studies are sorted.

## Revision 4: paraphrased claims

`materials/`
- `paraphrase_worksheet.csv`: the 37 claim pairs as given to the paraphraser (unlabeled A/B pairs in a seeded random order).
- `instructions_for_paraphraser.md`: the instructions the paraphraser received.
- `paraphrases_returned.csv`: the paraphrases as returned, unedited.
- `paraphrase_worksheet_filled.csv`: the original claims next to their paraphrases.
- `pair_key.csv`: maps each pair and letter to its study, label, and claim ID. `fallback_subset` marks the 20 studies (P01 to P20) fixed before the paraphrases were run.
- `validation_sheet.csv`: what the validator received (paraphrase, original claim, label, passages).
- `validation_decisions.csv`: the validator's pass/fail decisions (all 74 passed).
- `paraphrased_claims.csv`: the input to `run_rev4.py`.

`outputs/`: predictions from `run_rev4.py`. Before the paraphrased run, the
script rebuilt all 1,036 inputs, reran both models on the original claims,
and compared the results with `results/tables/ccsen_predictions.csv`. All
2,072 predicted labels matched (`reproduction_report.json`).

To rerun the models (GPU optional; needs `data/raw/ori_pqal.json` from `scripts/download_data.py`):

```bash
python revisions/rev4_paraphrase/run_rev4.py --repo . --mode reproduce --out rev4_outputs
python revisions/rev4_paraphrase/run_rev4.py --repo . --mode paraphrased \
    --claims revisions/rev4_paraphrase/materials/paraphrased_claims.csv --out rev4_outputs
```

The paraphrased mode refuses to run unless the reproduction check passed.


