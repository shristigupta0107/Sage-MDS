import re

class SummaryDecoder:

    def __init__(
        self,
        min_words=10,
        max_words=250,
        repetition_limit=0.5
    ):

        self.min_words = min_words
        self.max_words = max_words
        self.repetition_limit = repetition_limit

    def tokenize(self, text):

        return re.findall(
            r"\b\w+\b",
            text.lower()
        )

    def repetition_score(self, summary):

        words = self.tokenize(summary)

        if not words:
            return 1.0

        unique_words = set(words)

        return 1.0 - (
            len(unique_words) / len(words)
        )

    def validate(self, summary):

        if not summary or not summary.strip():

            return {
                "valid": False,
                "reason": "Empty summary"
            }

        words = self.tokenize(summary)

        if len(words) < self.min_words:

            return {
                "valid": False,
                "reason": "Summary is too short"
            }

        if len(words) > self.max_words:

            return {
                "valid": False,
                "reason": "Summary is too long"
            }

        repetition = self.repetition_score(summary)

        if repetition > self.repetition_limit:

            return {
                "valid": False,
                "reason": "Excessive word repetition"
            }

        return {
            "valid": True,
            "reason": "Summary passed basic checks"
        }

    def select_best(self, candidates):

        if not candidates:
            raise ValueError("No summary candidates provided.")

        valid_candidates = []

        for candidate in candidates:

            result = self.validate(candidate)

            if result["valid"]:

                valid_candidates.append(candidate)

        if not valid_candidates:

            return candidates[0]

        return max(
            valid_candidates,
            key=lambda text: len(self.tokenize(text))
        )