import torch


class CreditAssignment:

    def __init__(
        self,
        gamma=0.99,
        gae_lambda=0.95
    ):

        self.gamma = gamma
        self.gae_lambda = gae_lambda

    def calculate_returns(
        self,
        rewards,
        dones,
        next_value=0.0
    ):

        returns = []

        running_return = float(next_value)

        for reward, done in zip(
            reversed(rewards),
            reversed(dones)
        ):

            if done:
                running_return = 0.0

            running_return = (
                reward + self.gamma * running_return
            )

            returns.insert(0, running_return)

        return torch.tensor(
            returns,
            dtype=torch.float32
        )

    def calculate_gae(
        self,
        rewards,
        values,
        dones,
        next_value=0.0
    ):

        advantages = []

        gae = 0.0

        extended_values = list(values) + [
            float(next_value)
        ]

        for index in reversed(range(len(rewards))):

            non_terminal = 1.0 - float(dones[index])

            delta = (
                rewards[index]
                + self.gamma
                * extended_values[index + 1]
                * non_terminal
                - extended_values[index]
            )

            gae = (
                delta
                + self.gamma
                * self.gae_lambda
                * non_terminal
                * gae
            )

            advantages.insert(0, gae)

        return torch.tensor(
            advantages,
            dtype=torch.float32
        )

    def calculate_targets(
        self,
        rewards,
        values,
        dones,
        next_value=0.0
    ):

        advantages = self.calculate_gae(
            rewards,
            values,
            dones,
            next_value
        )

        returns = advantages + torch.tensor(
            values,
            dtype=torch.float32
        )

        return advantages, returns