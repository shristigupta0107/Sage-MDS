import re
from itertools import combinations

class HamiltonPackingReward:

    def __init__(
        self,
        coverage_weight=0.6,
        redundancy_weight=0.3,
        budget_weight=0.1
    ):

        self.coverage_weight = coverage_weight
        self.redundancy_weight = redundancy_weight
        self.budget_weight = budget_weight

    def tokenize(self, text):

        return set(
            re.findall(r"\b\w+\b", text.lower())
        )

    def calculate_coverage(
        self,
        source_documents,
        selected_sentences
    ):

        if isinstance(source_documents, str):
            source_documents = [source_documents]

        source_words = set()

        for document in source_documents:
            source_words.update(self.tokenize(document))

        selected_words = set()

        for sentence in selected_sentences:
            selected_words.update(self.tokenize(sentence))

        if not source_words:
            return 0.0

        return len(
            source_words.intersection(selected_words)
        ) / len(source_words)

    def calculate_redundancy(self, sentences):

        if len(sentences) < 2:
            return 0.0

        similarities = []

        for first, second in combinations(sentences, 2):

            words1 = self.tokenize(first)
            words2 = self.tokenize(second)

            union = words1.union(words2)

            if not union:
                similarity = 0.0

            else:
                similarity = (
                    len(words1.intersection(words2))
                    / len(union)
                )

            similarities.append(similarity)

        return sum(similarities) / len(similarities)

    def calculate_budget_efficiency(
        self,
        selected_sentences,
        max_tokens
    ):

        if max_tokens <= 0:
            return 0.0

        used_tokens = sum(
            len(sentence.split())
            for sentence in selected_sentences
        )

        return min(used_tokens / max_tokens, 1.0)

    def calculate_reward(
        self,
        source_documents,
        selected_sentences,
        max_tokens
    ):

        coverage = self.calculate_coverage(
            source_documents,
            selected_sentences
        )

        redundancy = self.calculate_redundancy(
            selected_sentences
        )

        efficiency = self.calculate_budget_efficiency(
            selected_sentences,
            max_tokens
        )

        reward = (
            self.coverage_weight * coverage
            - self.redundancy_weight * redundancy
            + self.budget_weight * efficiency
        )

        return {
            "reward": float(reward),
            "coverage": float(coverage),
            "redundancy": float(redundancy),
            "budget_efficiency": float(efficiency)
        }