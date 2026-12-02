
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression

from src.nli import relationship_coverage


def create_confidence_estimator():

    return LogisticRegression(
        max_iter=1000,
        random_state=42
    )


def prepare_confidence_features(dataset, clip=1e-6):

    dataset = dataset.copy()

    dataset["coverage"] = dataset.apply(
        lambda row: relationship_coverage(
            row["context"],
            row["claim"]
        ),
        axis=1
    )

    probabilities = dataset["entailment"].clip(
        lower=clip,
        upper=1 - clip
    )

    dataset["entailment_logit"] = np.log(
        probabilities / (1 - probabilities)
    )

    return dataset


def predict_support(dataset, estimator, features):

    return estimator.predict_proba(
        dataset[features]
    )[:, 1]


def calculate_risk_coverage(dataset):

    ranked = dataset.sort_values(
        ["support_probability", "example_id"],
        ascending=[False, True]
    ).reset_index(drop=True)

    accepted = np.arange(1, len(ranked) + 1)

    errors = (1 - ranked["target"]).cumsum()

    return pd.DataFrame({
        "acceptance_coverage": accepted / len(ranked),
        "risk": errors / accepted
    })
