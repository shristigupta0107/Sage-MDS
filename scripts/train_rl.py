import sys
import torch

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.reinforcement_learning.actor_critic import ActorCritic
from src.reinforcement_learning.rl_trainer import RLTrainer


OUTPUT_DIR = PROJECT_ROOT / "outputs" / "rl_checkpoints"


def train_rl():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    state_dim = 5
    hidden_dim = 128

    model = ActorCritic(
        state_dim=state_dim,
        hidden_dim=hidden_dim
    ).to(device)

    trainer = RLTrainer(model=model)

    print("RL model initialized.")
    print("Device:", device)

    # Actual training requires a compatible environment,
    # state representation and reward configuration.
    # Connect these through RLTrainer before training.

    print("RL trainer initialized.")
    print("Training is not started: verify trainer API and environment first.")

if __name__ == "__main__":
    train_rl()