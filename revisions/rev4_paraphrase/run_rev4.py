"""Revision 4: run the controlled benchmark with original or paraphrased claims.

Run on the machine that has the repository, the PubMedQA data
(data/raw/ori_pqal.json), and the two Hugging Face checkpoints.
Keep rev4_lib.py in the same folder as this script. From the repository root:

Step 1 (required first): reproduce the published predictions.
    python revisions/rev4_paraphrase/run_rev4.py --repo . --mode reproduce --out rev4_outputs

Step 2: run the validated paraphrased claims.
    python revisions/rev4_paraphrase/run_rev4.py --repo . --mode paraphrased \
        --claims revisions/rev4_paraphrase/materials/paraphrased_claims.csv --out rev4_outputs

Nothing in the repository is modified. Outputs go to --out only.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rev4_lib as L  # noqa: E402

PROB_TOLERANCE = 1e-4
BATCH_SIZE = 8  # as in notebook 12


def load_benchmark(repo):
    bench = pd.read_csv(Path(repo) / "data/annotations/ccsen_benchmark.csv",
                        dtype={"pmid": str}, keep_default_na=False)
    claims = (bench[bench["order"] == "target_first"]
              .drop_duplicates(["pmid", "expected"])
              [["pmid", "category", "expected", "claim", "target_passage", "distractor_passage"]]
              .reset_index(drop=True))
    claims["claim_id"] = claims["pmid"] + "_" + claims["expected"]
    example_ids = (bench.drop_duplicates(["pmid", "expected", "order"])
                   [["pmid", "expected", "order", "example_id"]])
    return bench, claims, example_ids


def build(repo, claims, example_ids):
    _, _, normalize = L.import_repo(repo)
    vectorizer = L.fit_vectorizer(repo)
    examples = L.expand_examples(claims)
    conditions, selections = L.build_conditions(examples, vectorizer, normalize)
    # Same row order as notebook 12: method blocks, each in example_id order.
    conditions = conditions.merge(example_ids, on=["pmid", "expected", "order"], validate="many_to_one")
    selections = selections.merge(example_ids, on=["pmid", "expected", "order"], validate="one_to_one")
    conditions["method"] = pd.Categorical(conditions["method"], L.METHODS, ordered=True)
    conditions = conditions.sort_values(["method", "example_id"]).reset_index(drop=True)
    conditions["method"] = conditions["method"].astype(str)
    return conditions, selections.sort_values("example_id").reset_index(drop=True)


def load_models(repo):
    from transformers import AutoModelForSequenceClassification, AutoTokenizer
    revisions = pd.read_csv(Path(repo) / "results/tables/nli_model_revisions.csv")
    for _, cfg in revisions.iterrows():
        tokenizer = AutoTokenizer.from_pretrained(cfg["checkpoint"], revision=cfg["revision"])
        model = AutoModelForSequenceClassification.from_pretrained(cfg["checkpoint"], revision=cfg["revision"])
        model.eval()
        labels = {i: label.lower() for i, label in model.config.id2label.items()}
        assert labels == {0: "contradiction", 1: "entailment", 2: "neutral"}, labels
        yield cfg["model"], model, tokenizer


def predict(conditions, repo):
    sys.path.insert(0, str(Path(repo).resolve()))
    from src.nli import score_batch
    outputs = []
    for model_name, model, tokenizer in load_models(repo):
        for method in L.METHODS:
            block = conditions[conditions["method"] == method].reset_index(drop=True)
            lengths = [len(ids) for ids in tokenizer(block["input_context"].tolist(),
                                                      block["claim"].tolist(),
                                                      truncation=False)["input_ids"]]
            assert max(lengths) <= 512, (model_name, method, max(lengths))
            scores = []
            for start in range(0, len(block), BATCH_SIZE):
                batch = block.iloc[start:start + BATCH_SIZE]
                scores.extend(score_batch(batch["input_context"].tolist(),
                                          batch["claim"].tolist(), model, tokenizer))
            scored = pd.concat([block, pd.DataFrame(scores)], axis=1)
            scored["prediction"] = scored[["contradiction", "entailment", "neutral"]].idxmax(axis=1)
            scored["correct"] = scored["prediction"] == scored["expected"]
            scored["model"] = model_name
            outputs.append(scored)
            print(f"{model_name:10s} {method:22s} accuracy {scored['correct'].mean():.4f}", flush=True)
        del model, tokenizer
    return pd.concat(outputs, ignore_index=True)


def check_reproduction(predictions, repo):
    saved = pd.read_csv(Path(repo) / "results/tables/ccsen_predictions.csv", dtype={"pmid": str})
    key = ["model", "method", "example_id"]
    merged = predictions.merge(saved[key + ["prediction", "contradiction", "entailment", "neutral"]],
                               on=key, suffixes=("", "_saved"), validate="one_to_one")
    report = {
        "rows_new": len(predictions), "rows_saved": len(saved), "rows_matched": len(merged),
        "label_mismatches": int((merged["prediction"] != merged["prediction_saved"]).sum()),
        "max_probability_difference": float(max(
            (merged[c] - merged[f"{c}_saved"]).abs().max()
            for c in ("contradiction", "entailment", "neutral"))),
    }
    new_acc = predictions.groupby(["model", "method"])["correct"].mean()
    old_acc = saved.groupby(["model", "method"])["correct"].mean()
    report["accuracy_mismatches"] = int((new_acc.round(10) != old_acc.reindex(new_acc.index).round(10)).sum())
    report["passed"] = (report["rows_matched"] == report["rows_saved"] == 2072
                        and report["label_mismatches"] == 0
                        and report["accuracy_mismatches"] == 0
                        and report["max_probability_difference"] <= PROB_TOLERANCE)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--mode", choices=["reproduce", "paraphrased"], required=True)
    parser.add_argument("--claims", help="paraphrased_claims.csv (columns: claim_id, claim)")
    parser.add_argument("--out", default="rev4_outputs")
    parser.add_argument("--skip-models", action="store_true", help="build and check inputs only")
    args = parser.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    bench, claims, example_ids = load_benchmark(args.repo)

    if args.mode == "paraphrased":
        marker = out / "reproduction_report.json"
        if not marker.exists() or not json.loads(marker.read_text())["passed"]:
            sys.exit("Run --mode reproduce first; it must pass before paraphrased claims are run.")
        new_claims = pd.read_csv(args.claims, keep_default_na=False)
        assert {"claim_id", "claim"} <= set(new_claims.columns), new_claims.columns
        assert new_claims["claim_id"].is_unique
        unknown = set(new_claims["claim_id"]) - set(claims["claim_id"])
        assert not unknown, f"Unknown claim_id values: {sorted(unknown)[:5]}"
        claims = (claims.drop(columns="claim")
                  .merge(new_claims[["claim_id", "claim"]], on="claim_id", validate="one_to_one"))
        per_study = claims.groupby("pmid").size()
        assert per_study.eq(2).all(), "Each included study needs both claims (whole-study exclusion)."
        print(f"Paraphrased claims: {len(claims)} from {claims['pmid'].nunique()} studies")

    conditions, selections = build(args.repo, claims, example_ids)
    prefix = args.mode
    selections.to_csv(out / f"{prefix}_selection.csv", index=False)

    if args.mode == "reproduce":
        key = ["pmid", "expected", "order", "method"]
        merged = conditions.merge(bench[key + ["input_context"]], on=key,
                                  suffixes=("", "_saved"), validate="one_to_one")
        identical = int((merged["input_context"] == merged["input_context_saved"]).sum())
        counts = selections["selection"].value_counts().to_dict()
        print(f"Inputs identical to saved benchmark: {identical}/{len(bench)}; selection: {counts}")
        assert identical == len(bench) == 1036, "Rebuilt inputs differ from the saved benchmark."

    if args.skip_models:
        print("Inputs built and checked; models skipped.")
        return

    predictions = predict(conditions, args.repo)
    predictions.to_csv(out / f"{prefix}_predictions.csv", index=False)

    if args.mode == "reproduce":
        report = check_reproduction(predictions, args.repo)
        (out / "reproduction_report.json").write_text(json.dumps(report, indent=2))
        print(json.dumps(report, indent=2))
        if not report["passed"]:
            sys.exit("REPRODUCTION FAILED: do not run paraphrased claims.")
        print("Reproduction passed. You can now run --mode paraphrased.")
    print(f"Saved outputs to {out}/")


if __name__ == "__main__":
    main()
