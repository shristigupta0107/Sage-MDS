from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


class RedundancyEvaluator:

    def evaluate(self, summary):

        sentences = [
            sentence.strip()
            for sentence in summary.split(".")
            if sentence.strip()
        ]

        if len(sentences) < 2:
            return 0.0

        vectorizer = TfidfVectorizer()

        try:
            vectors = vectorizer.fit_transform(sentences)

        except ValueError:
            return 0.0

        similarity_matrix = cosine_similarity(vectors)

        total_similarity = 0.0
        pair_count = 0

        for i in range(len(sentences)):

            for j in range(i + 1, len(sentences)):

                total_similarity += similarity_matrix[i][j]
                pair_count += 1

        if pair_count == 0:
            return 0.0

        return float(total_similarity / pair_count)

    def evaluate_batch(self, summaries):

        return [
            self.evaluate(summary)
            for summary in summaries
        ]