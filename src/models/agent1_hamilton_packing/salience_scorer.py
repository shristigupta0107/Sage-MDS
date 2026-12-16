import re
from collections import Counter

class SalienceScorer:

    def __init__(self):

        self.stopwords = {
            "the", "is", "are", "was", "were",
            "a", "an", "and", "or", "but",
            "of", "to", "in", "on", "for",
            "with", "by", "at", "from", "as",
            "it", "this", "that", "these",
            "those", "be", "been", "being"
        }

    def tokenize(self, text):

        words = re.findall(r"\b[a-zA-Z]+\b", text.lower())

        return [
            word for word in words
            if word not in self.stopwords
        ]

    def score(self, sentences):

        if not sentences:
            return []

        tokenized = [
            self.tokenize(sentence)
            for sentence in sentences
        ]

        frequency = Counter()

        for words in tokenized:
            frequency.update(set(words))

        max_frequency = max(frequency.values(), default=1)

        scores = []

        for words in tokenized:

            if not words:
                scores.append(0.0)
                continue

            raw_score = sum(
                frequency[word]
                for word in set(words)
            )

            normalized_score = (
                raw_score / (len(set(words)) * max_frequency)
            )

            scores.append(float(normalized_score))

        return scores

    def score_sentence(self, sentence, all_sentences):

        scores = self.score(all_sentences)

        try:
            index = all_sentences.index(sentence)
            return scores[index]

        except ValueError:
            return 0.0