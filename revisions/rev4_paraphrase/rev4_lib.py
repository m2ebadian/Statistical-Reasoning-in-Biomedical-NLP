"""Shared code for Revision 4 (paraphrased-claims robustness experiment).

Rebuilds the controlled-benchmark inputs exactly as
notebooks/12_claim_conditioned_normalization.ipynb does, for any set of
claims. Nothing here is refit on evaluation data: the TF-IDF vectorizer is
fitted on the 300 development studies with the notebook's settings, and SEN
V4 is imported unchanged from the repository.
"""
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

METHODS = [
    "original", "global_sen", "oracle_target_sen", "oracle_distractor_sen",
    "automatic_ccsen", "retrieval_only", "retrieval_sen",
]


def import_repo(repo_root):
    """Make the repository's src package importable and return its helpers."""
    repo_root = str(Path(repo_root).resolve())
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from src.data_loader import load_split
    from src.retrieval import extract_passages
    from src.statistical_normalization import normalize_statistics_v4
    return load_split, extract_passages, normalize_statistics_v4


def fit_vectorizer(repo_root):
    """Notebook 12, cell 12: fit on development questions and passages."""
    load_split, extract_passages, _ = import_repo(repo_root)
    development = load_split("development")
    corpus = []
    for _, study in development.iterrows():
        corpus.append(study["question"])
        for passage in extract_passages(study):
            corpus.append(passage["text"])
    vectorizer = TfidfVectorizer(
        lowercase=True, stop_words="english", ngram_range=(1, 2), sublinear_tf=True
    )
    vectorizer.fit(corpus)
    assert len(development) == 300 and len(corpus) == 3132, (len(development), len(corpus))
    return vectorizer


def select(claim, passages, vectorizer):
    """Notebook 12, cell 13: unique highest positive TF-IDF cosine, else None."""
    scores = cosine_similarity(vectorizer.transform([claim]), vectorizer.transform(passages))[0]
    best = int(np.argmax(scores))
    if scores[best] <= 0:
        return None, scores
    if np.sum(np.isclose(scores, scores[best])) > 1:
        return None, scores
    return best, scores


def expand_examples(claims):
    """One row per claim and passage order (notebook 12, cell 11).

    `claims` needs: claim_id, pmid, category, expected, claim,
    target_passage, distractor_passage.
    """
    rows = []
    for _, c in claims.iterrows():
        for order in ("target_first", "distractor_first"):
            rows.append({**c.to_dict(), "order": order})
    return pd.DataFrame(rows)


def build_conditions(examples, vectorizer, normalize):
    """Notebook 12, cells 14 and 19: the seven evidence conditions."""
    records, selections = [], []
    for _, row in examples.iterrows():
        if row["order"] == "target_first":
            passages, target_index = [row["target_passage"], row["distractor_passage"]], 0
        else:
            passages, target_index = [row["distractor_passage"], row["target_passage"]], 1
        distractor_index = 1 - target_index
        normalized = [normalize(p) for p in passages]
        original = " ".join(passages)

        oracle_target = list(passages)
        oracle_target[target_index] = normalized[target_index]
        oracle_distractor = list(passages)
        oracle_distractor[distractor_index] = normalized[distractor_index]

        selected, scores = select(row["claim"], passages, vectorizer)
        automatic = list(passages)
        if selected is not None:
            automatic[selected] = normalize(passages[selected])
            retrieved, retrieved_sen = passages[selected], normalized[selected]
        else:
            retrieved, retrieved_sen = original, original

        contexts = {
            "original": original,
            "global_sen": " ".join(normalized),
            "oracle_target_sen": " ".join(oracle_target),
            "oracle_distractor_sen": " ".join(oracle_distractor),
            "automatic_ccsen": " ".join(automatic),
            "retrieval_only": retrieved,
            "retrieval_sen": retrieved_sen,
        }
        base = {k: row[k] for k in ("claim_id", "pmid", "category", "expected", "order", "claim")}
        for method in METHODS:
            records.append({**base, "method": method, "input_context": contexts[method]})
        selections.append({
            **base,
            "selected_index": selected,
            "target_score": scores[target_index],
            "distractor_score": scores[distractor_index],
            "margin": scores[target_index] - scores[distractor_index],
            "selection": "unresolved" if selected is None
            else ("target" if selected == target_index else "distractor"),
        })
    return pd.DataFrame(records), pd.DataFrame(selections)


# ---------------------------------------------------------------------------
# Lexical overlap with SEN annotation vocabulary (paper, Appendix C rules).
# Case-insensitive word matching, category specific:
#   significance: significant | significantly | significance
#   correlation:  correlation terminology AND a direction word
#   effect_ratio: higher | lower | equal  AND  odds | risk | hazard
# ---------------------------------------------------------------------------
SIGNIFICANCE = re.compile(r"\b(?:significant|significantly|significance)\b", re.I)
CORRELATION = re.compile(r"\b(?:correlat\w*)\b", re.I)
DIRECTION = re.compile(r"\b(?:positive|positively|negative|negatively)\b", re.I)
RATIO_DIRECTION = re.compile(r"\b(?:higher|lower|equal)\b", re.I)
RATIO_MEASURE = re.compile(r"\b(?:odds|risk|hazard)\b", re.I)


def shares_annotation_vocabulary(claim, category):
    if category == "significance":
        return bool(SIGNIFICANCE.search(claim))
    if category == "correlation":
        return bool(CORRELATION.search(claim) and DIRECTION.search(claim))
    if category == "effect_ratio":
        return bool(RATIO_DIRECTION.search(claim) and RATIO_MEASURE.search(claim))
    raise ValueError(category)


def paired_study_bootstrap(data, metric, method_a, method_b, n_bootstrap=5000, seed=42):
    """Copied from notebook 12, cell 32 (pmid must be a string column)."""
    study_scores = data.groupby(["pmid", "method"])[metric].mean().unstack()
    differences = (study_scores[method_a] - study_scores[method_b]).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    samples = rng.choice(differences, size=(n_bootstrap, len(differences)), replace=True)
    lower, upper = np.percentile(samples.mean(axis=1), [2.5, 97.5])
    return {"studies": len(differences), "difference": differences.mean(),
            "ci_lower": lower, "ci_upper": upper}
