import re


class CoverageEvaluator:

    def tokenize(self, text):

        return set(
            re.findall(r"\b\w+\b", text.lower())
        )

    def evaluate(self, source_documents, generated_summary):

        if isinstance(source_documents, str):
            source_documents = [source_documents]

        source_words = set()

        for document in source_documents:
            source_words.update(self.tokenize(document))

        summary_words = self.tokenize(generated_summary)

        if not source_words:
            return 0.0

        covered_words = source_words.intersection(summary_words)

        return len(covered_words) / len(source_words)

    def evaluate_batch(self, source_documents_batch, generated_summaries):

        return [
            self.evaluate(source, summary)
            for source, summary in zip(
                source_documents_batch,
                generated_summaries
            )
        ]