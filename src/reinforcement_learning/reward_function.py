import re
from itertools import combinations


class SharedRewardFunction:

    def __init__(
        self,
        relevance_weight=0.25,
        coverage_weight=0.35,
        redundancy_weight=0.20,
        faithfulness_weight=0.20
    ):

        weights = [
            relevance_weight,
            coverage_weight,
            redundancy_weight,
            faithfulness_weight
        ]

        if any(weight < 0 for weight in weights):
            raise ValueError("Reward weights cannot be negative.")

        if abs(sum(weights) - 1.0) > 1e-6:
            raise ValueError("Reward weights must sum to 1.")

        self.relevance_weight = relevance_weight
        self.coverage_weight = coverage_weight
        self.redundancy_weight = redundancy_weight
        self.faithfulness_weight = faithfulness_weight

    def tokenize(self, text):

        return set(
            re.findall(r"\b\w+\b", text.lower())
        )

    def calculate_coverage(
        self,
        source_documents,
        selected_sentences
    ):

        source_words = set()

        for document in source_documents:
            source_words.update(
                self.tokenize(document)
            )

        selected_words = set()

        for sentence in selected_sentences:
            selected_words.update(
                self.tokenize(sentence)
            )

        if not source_words:
            return 0.0

        return (
            len(source_words.intersection(selected_words))
            / len(source_words)
        )

    def calculate_redundancy(self, sentences):

        if len(sentences) < 2:
            return 0.0

        similarities = []

        for first, second in combinations(sentences, 2):

            words1 = self.tokenize(first)
            words2 = self.tokenize(second)

            union = words1.union(words2)

            if union:

                similarity = (
                    len(words1.intersection(words2))
                    / len(union)
                )

                similarities.append(similarity)

        if not similarities:
            return 0.0

        return sum(similarities) / len(similarities)

    def calculate_relevance(
        self,
        selected_sentences,
        salience_scores=None
    ):

        if not selected_sentences:
            return 0.0

        if salience_scores is None:
            return 0.5

        if len(salience_scores) != len(selected_sentences):
            raise ValueError(
                "Salience score count must match selected sentences."
            )

        return float(
            sum(salience_scores) / len(salience_scores)
        )

    def calculate_faithfulness(
        self,
        selected_sentences,
        source_documents
    ):

        if not selected_sentences:
            return 0.0

        source_words = set()

        for document in source_documents:
            source_words.update(
                self.tokenize(document)
            )

        if not source_words:
            return 0.0

        scores = []

        for sentence in selected_sentences:

            words = self.tokenize(sentence)

            if not words:
                scores.append(0.0)
                continue

            matching = words.intersection(
                source_words
            )

            scores.append(
                len(matching) / len(words)
            )

        return sum(scores) / len(scores)

    def calculate(
        self,
        source_documents,
        selected_sentences,
        max_tokens,
        salience_scores=None
    ):

        if isinstance(source_documents, str):
            source_documents = [source_documents]

        coverage = self.calculate_coverage(
            source_documents,
            selected_sentences
        )

        redundancy = self.calculate_redundancy(
            selected_sentences
        )

        relevance = self.calculate_relevance(
            selected_sentences,
            salience_scores
        )

        faithfulness = self.calculate_faithfulness(
            selected_sentences,
            source_documents
        )

        total_reward = (
            self.relevance_weight * relevance
            + self.coverage_weight * coverage
            - self.redundancy_weight * redundancy
            + self.faithfulness_weight * faithfulness
        )

        return {
            "total_reward": float(total_reward),
            "relevance": float(relevance),
            "coverage": float(coverage),
            "redundancy": float(redundancy),
            "faithfulness": float(faithfulness)
        }