import re

class SelfHealingGenerator:

    def __init__(
        self,
        max_retries=2,
        min_words=10,
        max_words=250
    ):

        self.max_retries = max_retries
        self.min_words = min_words
        self.max_words = max_words

    def clean(self, summary):

        if not summary:
            return ""

        summary = re.sub(
            r"\s+",
            " ",
            summary
        ).strip()

        return summary

    def is_valid(self, summary):

        if not summary:
            return False

        words = summary.split()

        if len(words) < self.min_words:
            return False

        if len(words) > self.max_words:
            return False

        return True

    def generate_with_recovery(
        self,
        generator,
        input_text
    ):

        last_summary = ""

        for attempt in range(self.max_retries + 1):

            try:

                summary = generator.generate(input_text)

                summary = self.clean(summary)

                last_summary = summary

                if self.is_valid(summary):

                    return {
                        "summary": summary,
                        "success": True,
                        "attempts": attempt + 1,
                        "status": "valid"
                    }

            except Exception as error:

                if attempt == self.max_retries:

                    return {
                        "summary": last_summary,
                        "success": False,
                        "attempts": attempt + 1,
                        "status": str(error)
                    }

        return {
            "summary": last_summary,
            "success": False,
            "attempts": self.max_retries + 1,
            "status": "Unable to generate a valid summary"
        }