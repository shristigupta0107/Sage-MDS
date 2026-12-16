from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class FaithfulnessEvaluator:

    def evaluate(self, source_documents, generated_summary):

        if isinstance(source_documents, str):
            source_documents = [source_documents]

        source_sentences = []

        for document in source_documents:

            source_sentences.extend(
                [
                    sentence.strip()
                    for sentence in document.split(".")
                    if sentence.strip()
                ]
            )

        summary_sentences = [
            sentence.strip()
            for sentence in generated_summary.split(".")
            if sentence.strip()
        ]

        if not summary_sentences or not source_sentences:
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

        max_similarities = similarity_matrix.max(axis=1)

        return float(max_similarities.mean())

    def evaluate_batch(self, source_documents_batch, generated_summaries):

        return [
            self.evaluate(source, summary)
            for source, summary in zip(
                source_documents_batch,
                generated_summaries
            )
        ]