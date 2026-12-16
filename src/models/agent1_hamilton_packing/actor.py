import torch
import torch.nn as nn

class Actor(nn.Module):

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

        logits = self.network(state)

        return logits.squeeze(-1)

    def get_probabilities(self, state):

        logits = self.forward(state)

        return torch.softmax(logits, dim=-1)