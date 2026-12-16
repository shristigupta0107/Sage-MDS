import re

class ContradictionDetector:

    def __init__(self):

        self.negation_words = {
            "not",
            "never",
            "no",
            "none",
            "neither",
            "cannot",
            "didn't",
            "isn't",
            "wasn't",
            "won't"
        }

    def tokenize(self, sentence):

        return re.findall(
            r"\b[\w']+\b",
            sentence.lower()
        )

    def extract_numbers(self, sentence):

        return re.findall(
            r"\b\d+(?:\.\d+)?%?\b",
            sentence
        )

    def has_negation(self, sentence):

        words = set(self.tokenize(sentence))

        return bool(
            words.intersection(self.negation_words)
        )

    def check_pair(self, sentence1, sentence2):

        words1 = set(self.tokenize(sentence1))
        words2 = set(self.tokenize(sentence2))

        common_words = words1.intersection(words2)

        if len(common_words) < 2:
            return {
                "possible_contradiction": False,
                "reason": "Insufficient lexical overlap"
            }

        negation1 = self.has_negation(sentence1)
        negation2 = self.has_negation(sentence2)

        if negation1 != negation2:

            return {
                "possible_contradiction": True,
                "reason": "Different negation patterns"
            }

        numbers1 = set(self.extract_numbers(sentence1))
        numbers2 = set(self.extract_numbers(sentence2))

        if numbers1 and numbers2 and numbers1 != numbers2:

            return {
                "possible_contradiction": True,
                "reason": "Different numerical values"
            }

        return {
            "possible_contradiction": False,
            "reason": "No simple contradiction signal found"
        }

    def detect(self, sentences):

        contradictions = []

        for i in range(len(sentences)):

            for j in range(i + 1, len(sentences)):

                result = self.check_pair(
                    sentences[i],
                    sentences[j]
                )

                if result["possible_contradiction"]:

                    contradictions.append({
                        "sentence_1": sentences[i],
                        "sentence_2": sentences[j],
                        "reason": result["reason"]
                    })

        return contradictions