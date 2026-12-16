from bert_score import score


class BERTScoreEvaluator:

    def __init__(self, model_type="distilbert-base-uncased"):

        self.model_type = model_type

    def evaluate(self, generated_summary, reference_summary):

        P, R, F1 = score(
            [generated_summary],
            [reference_summary],
            model_type=self.model_type,
            verbose=False
        )

        return {
            "bertscore_precision": float(P[0]),
            "bertscore_recall": float(R[0]),
            "bertscore_f1": float(F1[0])
        }

    def evaluate_batch(self, generated_summaries, reference_summaries):

        P, R, F1 = score(
            generated_summaries,
            reference_summaries,
            model_type=self.model_type,
            verbose=False
        )

        return [
            {
                "bertscore_precision": float(p),
                "bertscore_recall": float(r),
                "bertscore_f1": float(f)
            }
            for p, r, f in zip(P, R, F1)
        ]