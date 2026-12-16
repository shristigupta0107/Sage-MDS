import torch
import torch.nn as nn

class Critic(nn.Module):

    def __init__(
        self,
        input_dim=5,
        hidden_dim=64
    ):

        super().__init__()

        self.network = nn.Sequential(

            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),

            nn.Linear(hidden_dim, 1)
        )

    def forward(self, state):

        if state.ndim == 1:
            state = state.unsqueeze(0)

        values = self.network(state)

        return values.squeeze(-1)

    def evaluate_state(self, state):

        return self.forward(state)