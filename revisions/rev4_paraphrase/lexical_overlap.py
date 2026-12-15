"""Annotation-vocabulary overlap counts reported in the paper (Appendix: Lexical overlap).

Run from the repository root:
    python revisions/rev4_paraphrase/lexical_overlap.py
Counts distinct claims that contain category-specific SEN annotation vocabulary.
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rev4_lib import shares_annotation_vocabulary  # noqa: E402

for name in ("ccsen_benchmark.csv", "annotation_dependence_benchmark.csv"):
    d = pd.read_csv(Path("data/annotations") / name, dtype={"pmid": str})
    claims = d.drop_duplicates(["pmid", "claim"])
    n = sum(shares_annotation_vocabulary(c, k) for c, k in zip(claims["claim"], claims["category"]))
    print(f"{name}: {n} of {len(claims)} distinct claims share annotation vocabulary")

para = pd.read_csv("revisions/rev4_paraphrase/materials/paraphrased_claims.csv")
para["pmid"] = para["claim_id"].str.split("_").str[0]
cat = pd.read_csv("data/annotations/ccsen_benchmark.csv", dtype={"pmid": str}).drop_duplicates("pmid").set_index("pmid")["category"]
n = sum(shares_annotation_vocabulary(c, cat[p]) for c, p in zip(para["claim"], para["pmid"]))
print(f"paraphrased_claims.csv: {n} of {len(para)} paraphrased claims share annotation vocabulary")
