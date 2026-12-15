"""Revision 5: why CC-SEN modified only 2 of 73 SciFact pairs with normalizable statistics.

Run from the repository root:
    python revisions/rev5_scifact/rev5_scifact_breakdown.py
Uses only saved outputs in results/tables/.
"""
from pathlib import Path
import pandas as pd

T = Path("results/tables")
elig = pd.read_csv(T / "ccsen_scifact_eligibility.csv")
sel = pd.read_csv(T / "ccsen_scifact_selection.csv")
pred = pd.read_csv(T / "ccsen_scifact_predictions.csv")

d = sel.merge(elig[["example_id", "included"]], on="example_id")
d = d[d["included"]]
stat = d[d["normalizable_passages"] > 0]
unresolved = stat[~stat["resolved"]]
resolved = stat[stat["resolved"]]
no_stat = resolved[~resolved["selected_normalizable"]]
modified = resolved[resolved["selected_normalizable"]]

rows = [
    ("eligible pairs", len(d)),
    ("pairs with normalizable statistics", len(stat)),
    ("unresolved selections (tie or zero similarity)", len(unresolved)),
    ("selected sentence has no normalizable statistic", len(no_stat)),
    ("  of which the selected sentence is a gold rationale", int(no_stat["rationale_hit"].sum())),
    ("modified by CC-SEN", len(modified)),
    ("pairs with normalizable gold rationale", int(d["rationale_normalizable"].sum())),
]
out = pd.DataFrame(rows, columns=["quantity", "count"])
print(out.to_string(index=False))

# Accuracy on the 26 pairs with normalizable gold rationales
sub = pred[pred["rationale_normalizable"] & pred["example_id"].isin(d["example_id"])]
acc = sub.groupby(["model", "method"])["correct"].agg(["mean", "size"]).reset_index()
print(acc.to_string(index=False))

Path("revisions/rev5_scifact").mkdir(parents=True, exist_ok=True)
out.to_csv("revisions/rev5_scifact/scifact_breakdown.csv", index=False)
acc.to_csv("revisions/rev5_scifact/scifact_rationale_accuracy.csv", index=False)
