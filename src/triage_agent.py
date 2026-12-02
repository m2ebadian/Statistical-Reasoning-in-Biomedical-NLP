
import re
import numpy as np
import pandas as pd

from .retrieval import (
    tokenize,
    extract_passages,
    is_results_section
)

from .statistical_normalization import normalize_statistics_v4
from .claim_conditioned_normalization import prepare_ccsen_context
from .nli import score_batch


EVIDENCE_PATTERNS = {
    "hedging": r"\b(may|might|could|possibly|potentially|suggests?)\b",
    "uncertainty": r"\b(uncertain|unclear|inconclusive|unknown|inconsistent)\b",
    "further_research": r"\b(further|additional|more)\s+(research|studies|investigation)\b",
    "negation": r"\b(no|not|neither|nor|without|failed)\b",
    "non_significance": r"\b(not significant|not statistically significant|non-significant|no significant|nonsignificant)\b",
    "significance_terms": r"\b(significant|significantly|significance)\b",
    "contrast": r"\b(however|although|whereas|but|nevertheless)\b",
    "increase_terms": r"\b(increase[ds]?|increasing|higher|greater|improved)\b",
    "decrease_terms": r"\b(decrease[ds]?|decreasing|lower|reduced|less)\b",
    "comparison_terms": r"\b(compared|comparison|versus|vs|difference[s]?)\b",
    "p_value_reported": r"\bp\s*[<>=≤≥]",
    "confidence_interval_reported": r"\b(confidence interval|CI)\b"
}


def prepare_qa_input(question, context, results_available):

    normalized = normalize_statistics_v4(context)

    record = {
        "question": question,
        "context": context,
        "normalized_context": normalized,
        "model_text": question + " [EVIDENCE] " + context,
        "normalized_text": question + " [EVIDENCE] " + normalized,
        "results_available": int(results_available)
    }

    for name, pattern in EVIDENCE_PATTERNS.items():

        record[name] = np.log1p(
            len(re.findall(pattern, context, flags=re.IGNORECASE))
        )

    question_words = set(tokenize(question))
    context_words = set(tokenize(context))

    record["question_coverage"] = (
        len(question_words & context_words)
        / max(len(question_words), 1)
    )

    record["question_length"] = np.log1p(len(question.split()))

    record["context_length"] = np.log1p(len(context.split()))

    record["numeric_count"] = np.log1p(
        len(re.findall(r"\d+(?:\.\d+)?", context))
    )

    return pd.DataFrame([record])


class BiomedicalTriageAgent:

    def __init__(self, qa_bundle, vectorizer, model, tokenizer):

        self.qa_bundle = qa_bundle
        self.vectorizer = vectorizer
        self.model = model
        self.tokenizer = tokenizer

        self.model.eval()


    def verify_claim(self, claim, passages, threshold=0.5):

        passages = [p.strip() for p in passages if p.strip()]

        result = {
            "claim": claim,
            "prediction": None,
            "decision": "defer",
            "reason": None,
            "support_score": None,
            "probabilities": None,
            "selected_evidence": None,
            "normalized_context": None
        }

        if not claim.strip() or not passages:

            result["reason"] = "Missing claim or evidence"
            return result

        context, selected_index = prepare_ccsen_context(
            claim,
            passages,
            self.vectorizer
        )

        result["normalized_context"] = context

        if selected_index is not None:

            result["selected_evidence"] = passages[selected_index]

        token_count = len(
            self.tokenizer(
                context,
                claim,
                truncation=False,
                verbose=False
            )["input_ids"]
        )

        if token_count > 512:

            result["reason"] = "Evidence exceeds token limit"
            return result

        scores = score_batch(
            [context],
            [claim],
            self.model,
            self.tokenizer
        )[0]

        prediction = max(scores, key=scores.get)
        support = scores["entailment"]

        result["prediction"] = prediction
        result["support_score"] = support
        result["probabilities"] = scores

        if selected_index is None:

            result["reason"] = "Evidence selection unresolved"

        elif prediction != "entailment":

            result["reason"] = "Claim support not established"

        elif support < threshold:

            result["reason"] = "Low support score"

        else:

            result["decision"] = "accept_support"
            result["reason"] = "Support threshold satisfied"

        return result


    def answer_question(
        self,
        question,
        passages,
        results_available=False,
        model_name="sen_v4_evidence"
    ):

        result = {
            "question": question,
            "answer": None,
            "decision": "defer",
            "confidence": None,
            "probabilities": None,
            "reason": None,
            "evidence": passages
        }

        if not question.strip() or not any(
            p.strip() for p in passages
        ):

            result["reason"] = "Missing question or evidence"
            return result

        model_input = prepare_qa_input(
            question,
            " ".join(passages),
            results_available
        )

        classifier = self.qa_bundle["models"][model_name]

        threshold = self.qa_bundle["thresholds"][model_name]

        probabilities = classifier.predict_proba(model_input)[0]

        prediction = classifier.predict(model_input)[0]

        confidence = float(probabilities.max())

        result["answer"] = prediction
        result["confidence"] = confidence
        result["threshold"] = threshold

        result["probabilities"] = {
            label: float(probability)
            for label, probability in zip(
                classifier.classes_,
                probabilities
            )
        }

        if confidence >= threshold:

            result["decision"] = "accept_answer"
            result["reason"] = "Confidence threshold satisfied"

        else:

            result["reason"] = "Low answer confidence"

        return result


    def answer_study(self, study):

        passages = extract_passages(study)

        results = [
            passage for passage in passages
            if is_results_section(passage["section"])
        ]

        selected = results if results else passages

        result = self.answer_question(
            study["question"],
            [passage["text"] for passage in selected],
            results_available=bool(results)
        )

        result["pmid"] = study["pmid"]

        return result
