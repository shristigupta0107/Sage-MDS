from .rouge_evaluator import RougeEvaluator
from .bertscore_evaluator import BERTScoreEvaluator
from .coverage_evaluator import CoverageEvaluator
from .redundancy_evaluator import RedundancyEvaluator
from .faithfulness_evaluator import FaithfulnessEvaluator


class EvaluationPipeline:

    def __init__(self):

        self.rouge = RougeEvaluator()
        self.bertscore = BERTScoreEvaluator()
        self.coverage = CoverageEvaluator()
        self.redundancy = RedundancyEvaluator()
        self.faithfulness = FaithfulnessEvaluator()

    def evaluate_sample(
        self,
        source_documents,
        generated_summary,
        reference_summary
    ):

        results = {}

        results.update(
            self.rouge.evaluate(
                generated_summary,
                reference_summary
            )
        )

        results.update(
            self.bertscore.evaluate(
                generated_summary,
                reference_summary
            )
        )

        results["coverage"] = self.coverage.evaluate(
            source_documents,
            generated_summary
        )

        results["redundancy"] = self.redundancy.evaluate(
            generated_summary
        )

        results["faithfulness_proxy"] = self.faithfulness.evaluate(
            source_documents,
            generated_summary
        )

        return results

    def evaluate_batch(
        self,
        source_documents_batch,
        generated_summaries,
        reference_summaries
    ):

        results = []

        for source, generated, reference in zip(
            source_documents_batch,
            generated_summaries,
            reference_summaries
        ):

            sample_result = self.evaluate_sample(
                source,
                generated,
                reference
            )

            results.append(sample_result)

        return results