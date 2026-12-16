import torch
from torch.distributions import Categorical


class RLPolicy:

    def __init__(self, actor_critic):

        self.actor_critic = actor_critic

    def select_action(self, state, training=True):

        state = torch.as_tensor(
            state,
            dtype=torch.float32
        ).to(self.actor_critic.device)

        logits, value = self.actor_critic(state)

        probabilities = torch.softmax(
            logits,
            dim=-1
        )

        distribution = Categorical(
            probabilities
        )

        if training:

            action = distribution.sample()

        else:

            action = torch.argmax(probabilities)

        log_probability = distribution.log_prob(action)

        return (
            int(action.item()),
            log_probability,
            value
        )

    def get_action_probabilities(self, state):

        state = torch.as_tensor(
            state,
            dtype=torch.float32
        ).to(self.actor_critic.device)

        logits, _ = self.actor_critic(state)

        return torch.softmax(logits, dim=-1)