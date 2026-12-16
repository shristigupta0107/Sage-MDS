from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FactualityEvaluator:

    def evaluate(self, source_documents, generated_summary):

        if isinstance(source_documents, str):
            source_documents = [source_documents]

        source_sentences = []

        for document in source_documents:

            sentences = [
                sentence.strip()
                for sentence in document.split(".")
                if sentence.strip()
            ]

            source_sentences.extend(sentences)

        summary_sentences = [
            sentence.strip()
            for sentence in generated_summary.split(".")
            if sentence.strip()
        ]

        if not source_sentences or not summary_sentences:
            return 0.0

        all_sentences = source_sentences + summary_sentences

        vectorizer = TfidfVectorizer()

        try:
            vectors = vectorizer.fit_transform(all_sentences)

        except ValueError:
            return 0.0

        source_vectors = vectors[:len(source_sentences)]

        summary_vectors = vectors[len(source_sentences):]

        similarity_matrix = cosine_similarity(
            summary_vectors,
            source_vectors
        )

        best_matches = similarity_matrix.max(axis=1)

        factuality_score = best_matches.mean()

        return float(factuality_score)

    def evaluate_batch(
        self,
        source_documents_batch,
        generated_summaries
    ):

        results = []

        for source, summary in zip(
            source_documents_batch,
            generated_summaries
        ):

            score = self.evaluate(
                source,
                summary
            )

            results.append(score)

        return results