import torch

from src.reinforcement_learning import RLTrainer
from .training_loop import TrainingLoop
from .checkpoint_manager import CheckpointManager


class AgentTrainer:

    def __init__(
        self,
        agent,
        agent_name,
        checkpoint_dir,
        learning_rate=2e-5,
        device=None
    ):

        self.agent = agent

        self.agent_name = agent_name

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir
        )

        self.optimizer = None
        self.training_loop = None

        self.rl_trainer = None

        if self.agent_name == "agent1":

            self.rl_trainer = RLTrainer(
                state_dim=5,
                learning_rate=learning_rate,
                device=self.device
            )

        elif isinstance(self.agent, torch.nn.Module):

            self.agent = self.agent.to(self.device)

            self.optimizer = torch.optim.AdamW(
                self.agent.parameters(),
                lr=learning_rate
            )

            self.training_loop = TrainingLoop(
                model=self.agent,
                optimizer=self.optimizer,
                device=self.device
            )

    def train_rl(
        self,
        environment,
        episodes=100,
        save_path=None
    ):

        if self.agent_name != "agent1":

            raise ValueError(
                "RL training is configured for Agent 1."
            )

        history = self.rl_trainer.train(
            environment=environment,
            episodes=episodes,
            save_path=save_path
        )

        return history

    def train_supervised(
        self,
        train_loader,
        validation_loader=None,
        epochs=3
    ):

        if self.training_loop is None:

            raise ValueError(
                "Agent must be a trainable PyTorch model."
            )

        return self.training_loop.fit(
            train_loader=train_loader,
            validation_loader=validation_loader,
            epochs=epochs,
            checkpoint_manager=self.checkpoint_manager
        )

    def save(self, epoch=0, score=None):

        if self.rl_trainer is not None:

            path = self.checkpoint_manager.checkpoint_dir

            filepath = f"{path}/agent1_rl.pt"

            self.rl_trainer.save_checkpoint(filepath)

            return filepath

        if self.optimizer is None:

            raise ValueError(
                "No optimizer available for this agent."
            )

        return self.checkpoint_manager.save_checkpoint(
            model=self.agent,
            optimizer=self.optimizer,
            epoch=epoch,
            score=score
        )