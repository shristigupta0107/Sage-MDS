class MultiAgentTrainer:

    def __init__(
        self,
        agent1_trainer=None,
        agent2_trainer=None,
        agent3_trainer=None,
        shared_reward_function=None
    ):

        self.agent1_trainer = agent1_trainer
        self.agent2_trainer = agent2_trainer
        self.agent3_trainer = agent3_trainer

        self.shared_reward_function = (
            shared_reward_function
        )

        self.training_history = []

    def train_agent1(
        self,
        environment,
        episodes=100,
        save_path=None
    ):

        if self.agent1_trainer is None:

            raise ValueError(
                "Agent 1 trainer is not configured."
            )

        return self.agent1_trainer.train_rl(
            environment=environment,
            episodes=episodes,
            save_path=save_path
        )

    def train_agent2(
        self,
        train_loader,
        validation_loader=None,
        epochs=3
    ):

        if self.agent2_trainer is None:

            raise ValueError(
                "Agent 2 trainer is not configured."
            )

        return self.agent2_trainer.train_supervised(
            train_loader=train_loader,
            validation_loader=validation_loader,
            epochs=epochs
        )

    def train_agent3(
        self,
        train_loader,
        validation_loader=None,
        epochs=3
    ):

        if self.agent3_trainer is None:

            raise ValueError(
                "Agent 3 trainer is not configured."
            )

        return self.agent3_trainer.train_supervised(
            train_loader=train_loader,
            validation_loader=validation_loader,
            epochs=epochs
        )

    def calculate_shared_reward(
        self,
        source_documents,
        selected_sentences,
        max_tokens,
        salience_scores=None
    ):

        if self.shared_reward_function is None:

            raise ValueError(
                "Shared reward function is not configured."
            )

        return self.shared_reward_function.calculate(
            source_documents=source_documents,
            selected_sentences=selected_sentences,
            max_tokens=max_tokens,
            salience_scores=salience_scores
        )

    def record_results(
        self,
        agent_name,
        results
    ):

        self.training_history.append({
            "agent": agent_name,
            "results": results
        })

    def get_history(self):

        return self.training_history

    def save_all(self):

        saved_paths = {}

        if self.agent1_trainer is not None:

            saved_paths["agent1"] = (
                self.agent1_trainer.save()
            )

        if self.agent2_trainer is not None:

            saved_paths["agent2"] = (
                self.agent2_trainer.save()
            )

        if self.agent3_trainer is not None:

            saved_paths["agent3"] = (
                self.agent3_trainer.save()
            )

        return saved_paths