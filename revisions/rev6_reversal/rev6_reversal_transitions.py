"""Revision 6: how correct SEN V4 predictions changed under reversed SEN V4.

Run from the repository root:
    python revisions/rev6_reversal/rev6_reversal_transitions.py
Uses only results/tables/annotation_dependence_predictions.csv.
In that file, SEN V4 is annotation_condition == "correct_sen" and
reversed SEN V4 is annotation_condition == "incorrect_sen".
"""
from pathlib import Path
import pandas as pd

d = pd.read_csv("results/tables/annotation_dependence_predictions.csv")
key = ["model", "pmid", "example_id"]
sen = d[d["annotation_condition"] == "correct_sen"]
rev = d[d["annotation_condition"] == "incorrect_sen"]
m = sen.merge(rev[key + ["prediction"]], on=key, suffixes=("_sen", "_rev"), validate="one_to_one")
m = m[m["expected"].isin(["entailment", "contradiction"]) & m["correct"]]
opposite = {"entailment": "contradiction", "contradiction": "entailment"}

rows = []
for (model, label), g in m.groupby(["model", "expected"]):
    rows.append({
        "model": model, "reference_label": label, "correct_with_sen_v4": len(g),
        "opposite": int((g["prediction_rev"] == opposite[label]).sum()),
        "neutral": int((g["prediction_rev"] == "neutral").sum()),
        "still_correct": int((g["prediction_rev"] == label).sum()),
    })
out = pd.DataFrame(rows)
print(out.to_string(index=False))
tot = out.groupby("model")[["correct_with_sen_v4", "opposite", "neutral", "still_correct"]].sum()
tot["opposite_pct"] = (100 * tot["opposite"] / tot["correct_with_sen_v4"]).round(1)
print(tot.to_string())

Path("revisions/rev6_reversal").mkdir(parents=True, exist_ok=True)
out.to_csv("revisions/rev6_reversal/reversal_transitions.csv", index=False)
