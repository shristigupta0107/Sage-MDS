class RLExperiment:

    def __init__(self, agent=None, environment=None):

        self.agent = agent
        self.environment = environment

    def configure(self, agent, environment):

        self.agent = agent
        self.environment = environment

    def train(self, episodes=10):

        if self.agent is None or self.environment is None:

            raise ValueError(
                "RL agent and environment must be configured."
            )

        history = []

        for episode in range(episodes):

            state = self.environment.reset()

            done = False
            total_reward = 0.0

            while not done:

                action = self.agent.select_action(state)

                next_state, reward, done, info = (
                    self.environment.step(action)
                )

                self.agent.update(
                    state,
                    action,
                    reward,
                    next_state,
                    done
                )

                total_reward += reward
                state = next_state

            history.append({
                "episode": episode + 1,
                "total_reward": total_reward
            })

            print(
                f"Episode {episode + 1}: "
                f"Reward = {total_reward:.4f}"
            )

        return history

    def generate(self, documents):

        if self.agent is None:

            raise ValueError(
                "RL agent has not been configured."
            )

        if not hasattr(self.agent, "generate"):

            raise NotImplementedError(
                "The configured RL agent must implement generate()."
            )

        return self.agent.generate(documents)

    def evaluate(self, dataset):

        if self.agent is None:

            raise ValueError(
                "RL agent has not been configured."
            )

        outputs = []

        for sample in dataset:

            summary = self.generate(
                sample["documents"]
            )

            outputs.append({
                "id": sample.get("id"),
                "generated_summary": summary,
                "reference_summary": sample.get(
                    "reference_summary", ""
                )
            })

        return outputs

if __name__ == "__main__":

    experiment = RLExperiment()

    print(
        "RL experiment initialized. "
        "Attach the trained agent and environment before running."
    )