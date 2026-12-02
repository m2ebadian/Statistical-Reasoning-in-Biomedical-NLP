
import numpy as np

from sklearn.metrics.pairwise import cosine_similarity

from .statistical_normalization import normalize_statistics_v4


def select_claim_evidence(claim, passages, vectorizer):

    if not passages:
        return None, np.array([])

    claim_vector = vectorizer.transform([claim])

    passage_vectors = vectorizer.transform(passages)

    scores = cosine_similarity(
        claim_vector,
        passage_vectors
    ).flatten()

    selected_index = int(np.argmax(scores))

    if scores[selected_index] <= 0:

        return None, scores

    if np.isclose(
        scores,
        scores[selected_index]
    ).sum() > 1:

        return None, scores

    return selected_index, scores


def prepare_ccsen_context(claim, passages, vectorizer):

    selected_index, scores = select_claim_evidence(
        claim,
        passages,
        vectorizer
    )

    transformed = list(passages)

    if selected_index is not None:

        transformed[selected_index] = (
            normalize_statistics_v4(
                passages[selected_index]
            )
        )

    return " ".join(transformed), selected_index
