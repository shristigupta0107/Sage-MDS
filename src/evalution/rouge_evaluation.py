from rouge_score import rouge_scorer


class RougeEvaluator:

    def __init__(self):
        self.scorer = rouge_scorer.RougeScorer(
            ["rouge1", "rouge2", "rougeL"],
            use_stemmer=True
        )

    def evaluate(self, generated_summary, reference_summary):

        scores = self.scorer.score(
            reference_summary,
            generated_summary
        )

        return {
            "rouge1": scores["rouge1"].fmeasure,
            "rouge2": scores["rouge2"].fmeasure,
            "rougeL": scores["rougeL"].fmeasure
        }

    def evaluate_batch(self, generated_summaries, reference_summaries):

        results = []

        for generated, reference in zip(
            generated_summaries,
            reference_summaries
        ):
            results.append(
                self.evaluate(generated, reference)
            )

        return results