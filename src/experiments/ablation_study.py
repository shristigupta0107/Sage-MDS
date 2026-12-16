class AblationStudy:

    def __init__(self, experiment_runner=None):

        self.experiment_runner = experiment_runner

    def set_runner(self, experiment_runner):

        self.experiment_runner = experiment_runner

    def run_variant(self, name, dataset, configuration):

        if self.experiment_runner is None:

            raise ValueError(
                "Experiment runner has not been configured."
            )

        results = self.experiment_runner(
            dataset,
            configuration
        )

        return {
            "variant": name,
            "results": results
        }

    def run_all(self, dataset, experiment_runner=None):

        if experiment_runner is not None:
            self.experiment_runner = experiment_runner

        if self.experiment_runner is None:

            raise ValueError(
                "A compatible experiment runner is required."
            )

        variants = {

            "without_hamilton_packing": {
                "agent1_enabled": False,
                "agent2_enabled": True,
                "agent3_enabled": True,
                "rl_enabled": True
            },

            "without_aggregation": {
                "agent1_enabled": True,
                "agent2_enabled": False,
                "agent3_enabled": True,
                "rl_enabled": True
            },

            "without_rl": {
                "agent1_enabled": True,
                "agent2_enabled": True,
                "agent3_enabled": True,
                "rl_enabled": False
            },

            "without_faithfulness_component": {
                "agent1_enabled": True,
                "agent2_enabled": True,
                "agent3_enabled": True,
                "rl_enabled": True,
                "faithfulness_reward_enabled": False
            },

            "full_model": {
                "agent1_enabled": True,
                "agent2_enabled": True,
                "agent3_enabled": True,
                "rl_enabled": True,
                "faithfulness_reward_enabled": True
            }
        }

        study_results = []

        for name, configuration in variants.items():

            result = self.run_variant(
                name,
                dataset,
                configuration
            )

            study_results.append(result)

        return study_results

if __name__ == "__main__":

    study = AblationStudy()

    print(
        "Ablation study initialized. "
        "Configure an experiment runner before execution."
    )