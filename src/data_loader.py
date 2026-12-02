import json
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_PATH = DATA_DIR / "raw" / "ori_pqal.json"
SPLIT_DIR = DATA_DIR / "splits"


def load_pubmedqa():
    """Load the labeled PubMedQA dataset."""

    with open(RAW_DATA_PATH, "r", encoding="utf-8") as file:
        raw_data = json.load(file)

    records = []

    for pmid, study in raw_data.items():

        contexts = study["CONTEXTS"]
        sections = study["LABELS"]

        records.append({
            "pmid": str(pmid),
            "question": study["QUESTION"],
            "label": study["final_decision"],
            "contexts": contexts,
            "sections": sections,
            "abstract": " ".join(contexts)
        })

    return pd.DataFrame(records)


def load_split(split_name):
    """Load studies belonging to a preserved dataset split."""

    dataset = load_pubmedqa()

    split = pd.read_csv(
        SPLIT_DIR / f"{split_name}.csv",
        dtype={"pmid": str}
    )

    return (
        dataset.set_index("pmid")
        .loc[split["pmid"]]
        .reset_index()
    )