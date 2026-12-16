import torch
import torch.nn as nn


class ActorCritic(nn.Module):

    def __init__(
        self,
        state_dim=5,
        hidden_dim=64,
        action_dim=2,
        device=None
    ):

        super().__init__()

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.shared_network = nn.Sequential(

            nn.Linear(state_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU()
        )

        self.actor = nn.Linear(
            hidden_dim,
            action_dim
        )

        self.critic = nn.Linear(
            hidden_dim,
            1
        )

        self.to(self.device)

    def forward(self, state):

        if state.ndim == 1:
            state = state.unsqueeze(0)

        state = state.to(self.device)

        features = self.shared_network(state)

        action_logits = self.actor(features)

        state_value = self.critic(features)

        return (
            action_logits.squeeze(0),
            state_value.squeeze(-1)
        )

    def get_value(self, state):

        _, value = self.forward(state)

        return value

    def get_action_logits(self, state):

        logits, _ = self.forward(state)

        return logits