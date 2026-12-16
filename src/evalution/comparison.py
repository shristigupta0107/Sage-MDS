class ModelComparison:

    def compare(self, model_results):

        comparison = {}

        for model_name, metrics in model_results.items():

            comparison[model_name] = {
                metric: value
                for metric, value in metrics.items()
            }

        return comparison

    def get_best_model(self, comparison, metric="rouge1"):

        valid_models = {
            model: scores
            for model, scores in comparison.items()
            if metric in scores
        }

        if not valid_models:
            return None

        return max(
            valid_models,
            key=lambda model: valid_models[model][metric]
        )