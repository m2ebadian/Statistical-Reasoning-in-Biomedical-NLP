"""Revision 4 analysis: original versus paraphrased claims on the same studies.

Run from the repository root (see revisions/README.md):
    python revisions/rev4_paraphrase/analyze_rev4.py --repo . \
        --outputs revisions/rev4_paraphrase/outputs \
        --claims revisions/rev4_paraphrase/materials/paraphrased_claims.csv \
        --report revisions/rev4_paraphrase/results
Add --subset-key revisions/rev4_paraphrase/materials/pair_key.csv to restrict
the analysis to the predetermined 20-study subset (fallback_subset == True).
Reads only saved predictions and selections; runs no models.
"""
import argparse
from pathlib import Path

import pandas as pd

import rev4_lib as L


def accuracy_table(pred):
    table = pred.groupby(["model", "method"])["correct"].mean().mul(100).rename("accuracy").to_frame()
    contra = pred[pred["expected"] == "contradiction"]
    fs = (contra["prediction"] == "entailment").groupby([contra["model"], contra["method"]]).mean().mul(100)
    table["false_support"] = fs
    return table


def gain(pred, a, b):
    out = {}
    for model, group in pred.groupby("model"):
        r = L.paired_study_bootstrap(group, "correct", a, b)
        out[model] = {k: (100 * v if k != "studies" else v) for k, v in r.items()}
    return out


def gain_change(orig, para, a, b):
    """Paired study-level CI for (a - b | paraphrased) - (a - b | original)."""
    out = {}
    for model in sorted(orig["model"].unique()):
        rows = []
        for label, pred in (("orig", orig), ("para", para)):
            g = pred[pred["model"] == model]
            per = g.groupby(["pmid", "method"])["correct"].mean().unstack()
            rows.append(pd.DataFrame({"pmid": per.index, "method": label, "gain": (per[a] - per[b]).values}))
        r = L.paired_study_bootstrap(pd.concat(rows), "gain", "para", "orig")
        out[model] = {k: (100 * v if k != "studies" else v) for k, v in r.items()}
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--repo", required=True)
    p.add_argument("--outputs", required=True)
    p.add_argument("--claims", required=True)
    p.add_argument("--report", default="rev4_results")
    p.add_argument("--subset-key", help="pair_key.csv; keep only studies with fallback_subset == True")
    args = p.parse_args()
    out_dir, report = Path(args.outputs), Path(args.report)
    report.mkdir(parents=True, exist_ok=True)

    read = lambda name: pd.read_csv(out_dir / name, dtype={"pmid": str})
    para_pred, para_sel = read("paraphrased_predictions.csv"), read("paraphrased_selection.csv")
    orig_pred, orig_sel = read("reproduce_predictions.csv"), read("reproduce_selection.csv")
    if args.subset_key:
        key = pd.read_csv(args.subset_key, dtype={"pmid": str})
        keep = set(key.loc[key["fallback_subset"], "pmid"])
        para_pred = para_pred[para_pred["pmid"].isin(keep)]
        para_sel = para_sel[para_sel["pmid"].isin(keep)]
    studies = sorted(para_pred["pmid"].unique())
    orig_pred = orig_pred[orig_pred["pmid"].isin(studies)]   # same studies on both sides
    orig_sel = orig_sel[orig_sel["pmid"].isin(studies)]
    for d in (orig_pred, para_pred):
        d["correct"] = d["correct"].astype(str).eq("True")
    print(f"Studies compared: {len(studies)}")

    lines = [f"Studies compared: {len(studies)} (examples per version: {len(para_sel)})", ""]

    # 1. Lexical overlap with annotation vocabulary, and TF-IDF similarity to the target.
    for label, sel in (("Original", orig_sel), ("Paraphrased", para_sel)):
        claims = sel.drop_duplicates(["pmid", "expected"])
        overlap = sum(L.shares_annotation_vocabulary(c, k) for c, k in zip(claims["claim"], claims["category"]))
        lines.append(f"{label}: annotation-vocabulary overlap {overlap}/{len(claims)}; "
                     f"mean claim-target cosine {sel['target_score'].mean():.3f}; "
                     f"mean target-minus-distractor margin {sel['margin'].mean():.3f}; "
                     f"selection {sel['selection'].value_counts().to_dict()}")
    lines.append("")

    # 2. Accuracy and false support for all seven conditions.
    table = accuracy_table(orig_pred).join(accuracy_table(para_pred), lsuffix="_orig", rsuffix="_para")
    table["accuracy_change"] = table["accuracy_para"] - table["accuracy_orig"]
    table = table.reindex(pd.MultiIndex.from_product([sorted(para_pred["model"].unique()), L.METHODS]))
    table.round(1).to_csv(report / "accuracy_by_condition.csv")
    lines += ["Accuracy (%) and false support (%):", table.round(1).to_string(), ""]

    # 3. Key gains, before and after paraphrasing, and their change.
    rows = []
    for name, a, b in (("placement (target - distractor)", "oracle_target_sen", "oracle_distractor_sen"),
                       ("CC-SEN - global SEN", "automatic_ccsen", "global_sen")):
        g_orig, g_para, change = gain(orig_pred, a, b), gain(para_pred, a, b), gain_change(orig_pred, para_pred, a, b)
        for model in sorted(g_orig):
            rows.append({"gain": name, "model": model,
                         "original": g_orig[model]["difference"],
                         "original_ci": f"[{g_orig[model]['ci_lower']:.1f}, {g_orig[model]['ci_upper']:.1f}]",
                         "paraphrased": g_para[model]["difference"],
                         "paraphrased_ci": f"[{g_para[model]['ci_lower']:.1f}, {g_para[model]['ci_upper']:.1f}]",
                         "change": change[model]["difference"],
                         "change_ci": f"[{change[model]['ci_lower']:.1f}, {change[model]['ci_upper']:.1f}]"})
    gains = pd.DataFrame(rows)
    gains.round(1).to_csv(report / "gains.csv", index=False)
    lines += ["Gains (percentage points, paired study-level bootstrap, 5,000 resamples):",
              gains.round(1).to_string(index=False)]

    text = "\n".join(lines)
    (report / "summary.txt").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
