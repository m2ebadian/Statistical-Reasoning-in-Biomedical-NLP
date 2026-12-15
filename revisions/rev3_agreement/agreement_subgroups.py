"""Revision 3: agreement/conflict subgroup analysis for the controlled benchmark.

Reads the saved predictions (no model inference) and uses the same
paired study-level bootstrap as notebook 12 (paired_study_bootstrap,
numpy default_rng(42), 5,000 resamples, percentile 95% CI).

Run from the repository root:
    python revisions/rev3_agreement/agreement_subgroups.py
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RANDOM_STATE = 42
SIG = "statistically significant at alpha=0.05"
ANNOTATION = re.compile(
    r"\[((?:not )?statistically significant at alpha=0\.05"
    r"|significance cannot be determined)\]"
)


def paired_study_bootstrap(data, metric, method_a, method_b, n_bootstrap=5000):
    # Copied from notebooks/12_claim_conditioned_normalization.ipynb (cell 32).
    study_scores = data.groupby(["pmid", "method"])[metric].mean().unstack()
    differences = (study_scores[method_a] - study_scores[method_b]).dropna().to_numpy()
    rng = np.random.default_rng(RANDOM_STATE)
    samples = rng.choice(differences, size=(n_bootstrap, len(differences)), replace=True)
    lower, upper = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return {"studies": len(differences), "difference": differences.mean(),
            "ci_lower": lower, "ci_upper": upper}


def passage_label(text):
    """Uniform significance label of a passage from its determinate p-value annotations."""
    labels = set()
    for match in ANNOTATION.findall(text):
        if match == SIG:
            labels.add("significant")
        elif match.startswith("not"):
            labels.add("not_significant")
    if not labels:
        return "none"
    return labels.pop() if len(labels) == 1 else "mixed"


def main(repo_root, output_csv):
    predictions = pd.read_csv(
        Path(repo_root) / "results/tables/ccsen_predictions.csv", dtype={"pmid": str}
    )
    predictions["correct"] = predictions["correct"].astype(bool).astype(float)

    # Sanity check: reproduce the reported target-vs-distractor CIs.
    for model, group in predictions.groupby("model"):
        r = paired_study_bootstrap(group, "correct", "oracle_target_sen", "oracle_distractor_sen")
        print(f"check {model}: {100*r['difference']:.1f} [{100*r['ci_lower']:.1f}, {100*r['ci_upper']:.1f}]")

    # Group assignment from the annotated passages (identical for both models).
    ref = predictions[(predictions["model"] == "DeBERTa")
                      & (predictions["order"] == "target_first")
                      & (predictions["expected"] == "entailment")]
    target = ref[ref["method"] == "oracle_target_sen"].set_index("pmid")["input_context"].map(passage_label)
    distractor = ref[ref["method"] == "oracle_distractor_sen"].set_index("pmid")["input_context"].map(passage_label)

    groups = {}
    for pmid in target.index:
        t, d = target[pmid], distractor[pmid]
        if t in ("none", "mixed") or d in ("none", "mixed"):
            groups[pmid] = "not_comparable"
        else:
            groups[pmid] = "agree" if t == d else "conflict"
    predictions["group"] = predictions["pmid"].map(groups)
    print("groups:", pd.Series(groups).value_counts().to_dict())

    rows = []
    for (model, group_name), data in predictions.groupby(["model", "group"]):
        acc = data.groupby("method")["correct"].mean()
        r = paired_study_bootstrap(data, "correct", "oracle_target_sen", "oracle_distractor_sen")
        rows.append({"model": model, "group": group_name, "studies": r["studies"],
                     "target_only": 100 * acc["oracle_target_sen"],
                     "distractor_only": 100 * acc["oracle_distractor_sen"],
                     "effect": 100 * r["difference"],
                     "ci_lower": 100 * r["ci_lower"], "ci_upper": 100 * r["ci_upper"]})

    # Optional contrast: (target - distractor) in conflict minus in agree,
    # resampling studies independently within each group.
    for model, data in predictions.groupby("model"):
        per_study = (data.groupby(["pmid", "method"])["correct"].mean().unstack())
        eff = (per_study["oracle_target_sen"] - per_study["oracle_distractor_sen"])
        conflict = eff[[p for p in eff.index if groups[p] == "conflict"]].to_numpy()
        agree = eff[[p for p in eff.index if groups[p] == "agree"]].to_numpy()
        rng = np.random.default_rng(RANDOM_STATE)
        c = rng.choice(conflict, size=(5000, len(conflict))).mean(axis=1)
        a = rng.choice(agree, size=(5000, len(agree))).mean(axis=1)
        lower, upper = np.percentile(c - a, [2.5, 97.5])
        rows.append({"model": model, "group": "conflict_minus_agree",
                     "studies": len(conflict) + len(agree),
                     "effect": 100 * (conflict.mean() - agree.mean()),
                     "ci_lower": 100 * lower, "ci_upper": 100 * upper})

    out = pd.DataFrame(rows)
    out.to_csv(output_csv, index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    root = sys.argv[1] if len(sys.argv) > 1 else "."
    out = sys.argv[2] if len(sys.argv) > 2 else "revisions/rev3_agreement/agreement_subgroups.csv"
    main(root, out)
