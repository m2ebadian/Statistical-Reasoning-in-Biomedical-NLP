import re
from collections import Counter

import numpy as np
import pandas as pd

from sklearn.feature_extraction.text import (
    TfidfVectorizer,
    ENGLISH_STOP_WORDS
)
from sklearn.metrics.pairwise import cosine_similarity


def extract_passages(study):
    """Extract passages from the sections of an abstract."""

    passages = []

    for context, section in zip(study["contexts"], study["sections"]):

        if "CONCLUSION" in section.upper():
            continue

        sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z])", context)

        for sentence in sentences:

            sentence = sentence.strip()

            if sentence:

                passages.append({
                    "text": sentence,
                    "section": section,
                    "index": len(passages)
                })

    return passages


def tokenize(text):
    """Tokenize text and remove common stop words."""

    words = re.findall(r"\b\w+\b", text.lower())

    return [
        word for word in words
        if word not in ENGLISH_STOP_WORDS
    ]


def is_results_section(section):
    """Check whether a section contains study results."""

    return bool(
        re.search(r"\b(results?|findings)\b", section.lower())
    )


class EvidenceRetriever:

    def __init__(self, dataset):

        corpus = []

        for _, study in dataset.iterrows():

            corpus.append(study["question"])

            for passage in extract_passages(study):
                corpus.append(passage["text"])

        # TF-IDF
        self.vectorizer = TfidfVectorizer(
            stop_words="english",
            ngram_range=(1, 2)
        )

        self.vectorizer.fit(corpus)

        # BM25
        document_frequency = Counter()

        for document in corpus:
            document_frequency.update(set(tokenize(document)))

        num_documents = len(corpus)

        self.idf = {}

        for word, frequency in document_frequency.items():

            self.idf[word] = np.log(
                1 + (num_documents - frequency + 0.5)
                / (frequency + 0.5)
            )

        self.average_length = np.mean([
            len(tokenize(document))
            for document in corpus
        ])


    def bm25_score(self, question, passage, k1=1.5, b=0.75):

        question_words = tokenize(question)
        passage_words = tokenize(passage)

        word_counts = Counter(passage_words)
        passage_length = len(passage_words)

        score = 0.0

        for word in question_words:

            frequency = word_counts[word]

            if frequency == 0:
                continue

            numerator = frequency * (k1 + 1)

            denominator = frequency + k1 * (
                1 - b + b * passage_length / self.average_length
            )

            score += self.idf.get(word, 0) * numerator / denominator

        return score


    def retrieve_tfidf(self, question, passages, top_k=3):

        texts = [passage["text"] for passage in passages]

        question_vector = self.vectorizer.transform([question])
        passage_vectors = self.vectorizer.transform(texts)

        scores = cosine_similarity(
            question_vector,
            passage_vectors
        )[0]

        ranked = pd.DataFrame(passages)
        ranked["score"] = scores

        return ranked.sort_values(
            "score", ascending=False
        ).head(top_k)


    def retrieve_bm25(self, question, passages, top_k=3):

        ranked = pd.DataFrame(passages)

        ranked["score"] = [
            self.bm25_score(question, passage["text"])
            for passage in passages
        ]

        return ranked.sort_values(
            "score", ascending=False
        ).head(top_k)


    def retrieve_results_tfidf(self, question, passages, top_k=3):

        ranked = self.retrieve_tfidf(
            question, passages, top_k=len(passages)
        ).copy()

        for index, passage in ranked.iterrows():

            if is_results_section(passage["section"]):
                ranked.loc[index, "score"] += 0.1

        return ranked.sort_values(
            "score", ascending=False
        ).head(top_k)


    def retrieve_results_bm25(self, question, passages, top_k=3):

        ranked = self.retrieve_bm25(
            question, passages, top_k=len(passages)
        ).copy()

        ranked["score"] = ranked["score"].astype(float)

        max_score = ranked["score"].max()

        if max_score > 0:
            ranked["score"] = ranked["score"] / max_score

        for index, passage in ranked.iterrows():

            if is_results_section(passage["section"]):
                ranked.loc[index, "score"] += 0.1

        return ranked.sort_values(
            "score", ascending=False
        ).head(top_k)


    def retrieve_results_only(self, question, passages):

        results = [
            passage for passage in passages
            if is_results_section(passage["section"])
        ]

        if results:
            return pd.DataFrame(results)

        return self.retrieve_tfidf(question, passages, top_k=3)