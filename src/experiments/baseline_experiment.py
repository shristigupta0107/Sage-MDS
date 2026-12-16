import re
from typing import List

class LeadBaseline:

    def __init__(self, max_sentences=3):
        self.max_sentences = max_sentences

    def split_sentences(self, text):

        sentences = re.split(
            r"(?<=[.!?])\s+",
            text.strip()
        )

        return [
            sentence.strip()
            for sentence in sentences
            if sentence.strip()
        ]

    def summarize(self, documents):

        if isinstance(documents, str):
            documents = [documents]

        selected_sentences = []

        for document in documents:

            sentences = self.split_sentences(document)

            selected_sentences.extend(
                sentences[:self.max_sentences]
            )

        return " ".join(selected_sentences)

    def run(self, dataset):

        outputs = []

        for sample in dataset:

            summary = self.summarize(
                sample["documents"]
            )

            outputs.append({
                "id": sample.get("id"),
                "generated_summary": summary
            })

        return outputs

class BaselineExperiment:

    def __init__(self, max_sentences=3):

        self.model = LeadBaseline(
            max_sentences=max_sentences
        )

    def run(self, dataset):

        return self.model.run(dataset)

if __name__ == "__main__":

    sample_documents = [
        "The first news article discusses a major event. "
        "It provides additional background information. "
        "It also describes the impact of the event."
    ]

    baseline = LeadBaseline(max_sentences=2)

    result = baseline.summarize(sample_documents)

    print("Baseline Summary:")
    print(result)