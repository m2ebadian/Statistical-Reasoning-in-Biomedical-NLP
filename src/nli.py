
import re

import pandas as pd
import torch

from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS


def score_batch(contexts, claims, nli_model, nli_tokenizer):

    encoded = nli_tokenizer(
        contexts,
        claims,
        padding=True,
        truncation=True,
        max_length=512,
        return_tensors="pt"
    )

    with torch.no_grad():

        outputs = nli_model(**encoded)

    probabilities = torch.softmax(
        outputs.logits,
        dim=1
    ).cpu().numpy()

    scores = []

    for row in probabilities:

        scores.append({
            "contradiction": float(row[0]),
            "entailment": float(row[1]),
            "neutral": float(row[2])
        })

    return scores


def evaluate_nli(
    dataset,
    normalize,
    nli_model,
    nli_tokenizer,
    batch_size=8
):

    results = dataset.copy()

    results["input_context"] = results["context"].apply(
        normalize
    )

    all_scores = []

    for start in range(0, len(results), batch_size):

        batch = results.iloc[start:start + batch_size]

        scores = score_batch(
            batch["input_context"].tolist(),
            batch["claim"].tolist(),
            nli_model,
            nli_tokenizer
        )

        all_scores.extend(scores)

    scores_df = pd.DataFrame(all_scores)

    results = pd.concat(
        [
            results.reset_index(drop=True),
            scores_df
        ],
        axis=1
    )

    results["prediction"] = scores_df.idxmax(axis=1)

    results["correct"] = (
        results["prediction"] == results["expected"]
    )

    return results


relationship_stopwords = set(ENGLISH_STOP_WORDS) | {
    "statistically",
    "significant",
    "significance",
    "reported",
    "finding",
    "findings",
    "difference",
    "differences",
    "positive",
    "negative",
    "positively",
    "negatively",
    "alpha",
    "level",
    "p",
    "r"
}


def relationship_terms(text):

    words = re.findall(
        r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*",
        text.lower()
    )

    return {
        word for word in words
        if word not in relationship_stopwords
    }


def relationship_coverage(premise, claim):

    premise_terms = relationship_terms(premise)
    claim_terms = relationship_terms(claim)

    if not claim_terms:
        return 0.0

    matched_terms = premise_terms & claim_terms

    return len(matched_terms) / len(claim_terms)
