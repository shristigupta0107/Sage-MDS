import os

import torch
import torch.nn.functional as F

from .actor_critic import ActorCritic
from .policy import RLPolicy
from .experience_buffer import ExperienceBuffer
from .credit_assignment import CreditAssignment


class RLTrainer:

    def __init__(
        self,
        state_dim=5,
        hidden_dim=64,
        learning_rate=1e-3,
        gamma=0.99,
        gae_lambda=0.95,
        entropy_weight=0.01,
        device=None
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.model = ActorCritic(
            state_dim=state_dim,
            hidden_dim=hidden_dim,
            device=self.device
        )

        self.policy = RLPolicy(
            self.model
        )

        self.optimizer = torch.optim.Adam(
            self.model.parameters(),
            lr=learning_rate
        )

        self.buffer = ExperienceBuffer()

        self.credit_assignment = CreditAssignment(
            gamma=gamma,
            gae_lambda=gae_lambda
        )

        self.entropy_weight = entropy_weight

    def collect_episode(self, environment):

        self.buffer.clear()

        state = environment.reset()

        done = False
        total_reward = 0.0

        while not done:

            action, log_probability, value = (
                self.policy.select_action(state)
            )

            next_state, reward, done, info = (
                environment.step(action)
            )

            self.buffer.add(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                done=done,
                log_probability=log_probability,
                value=value
            )

            total_reward += reward

            state = next_state

        return {
            "total_reward": total_reward,
            "selected_sentences": info["selected_sentences"],
            "used_tokens": info["used_tokens"],
            "episode_length": len(self.buffer)
        }

    def update_policy(self):

        if self.buffer.is_empty():
            return {}

        data = self.buffer.get_all()

        states = torch.stack([
            torch.as_tensor(state, dtype=torch.float32)
            for state in data["states"]
        ]).to(self.device)

        actions = torch.tensor(
            data["actions"],
            dtype=torch.long,
            device=self.device
        )

        rewards = data["rewards"]
        dones = data["dones"]

        values = torch.cat([
            value.detach().reshape(-1).cpu()
            for value in data["values"]
        ]).tolist()

        advantages, returns = (
            self.credit_assignment.calculate_targets(
                rewards=rewards,
                values=values,
                dones=dones
            )
        )

        advantages = advantages.to(self.device)
        returns = returns.to(self.device)

        advantages = (
            advantages - advantages.mean()
        ) / (
            advantages.std(unbiased=False) + 1e-8
        )

        logits, predicted_values = self.model(states)

        distributions = torch.distributions.Categorical(
            logits=logits
        )

        log_probabilities = distributions.log_prob(
            actions
        )

        entropy = distributions.entropy().mean()

        actor_loss = -(
            log_probabilities * advantages.detach()
        ).mean()

        critic_loss = F.mse_loss(
            predicted_values,
            returns
        )

        total_loss = (
            actor_loss
            + 0.5 * critic_loss
            - self.entropy_weight * entropy
        )

        self.optimizer.zero_grad()

        total_loss.backward()

        torch.nn.utils.clip_grad_norm_(
            self.model.parameters(),
            max_norm=1.0
        )

        self.optimizer.step()

        metrics = {
            "actor_loss": float(actor_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "entropy": float(entropy.detach().item()),
            "total_loss": float(total_loss.detach().item())
        }

        self.buffer.clear()

        return metrics

    def train(
        self,
        environment,
        episodes=100,
        save_path=None
    ):

        history = []

        for episode in range(episodes):

            episode_result = self.collect_episode(
                environment
            )

            update_metrics = self.update_policy()

            record = {
                "episode": episode + 1,
                "reward": episode_result["total_reward"],
                "selected_sentences":
                    len(episode_result["selected_sentences"]),
                "used_tokens": episode_result["used_tokens"],
                **update_metrics
            }

            history.append(record)

            print(
                f"Episode {episode + 1}/{episodes} | "
                f"Reward: {record['reward']:.4f} | "
                f"Actor Loss: {record.get('actor_loss', 0):.4f} | "
                f"Critic Loss: {record.get('critic_loss', 0):.4f}"
            )

        if save_path:

            self.save_checkpoint(save_path)

        return history

    def save_checkpoint(self, filepath):

        directory = os.path.dirname(filepath)

        if directory:
            os.makedirs(directory, exist_ok=True)

        torch.save(
            {
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict()
            },
            filepath
        )

    def load_checkpoint(self, filepath):

        checkpoint = torch.load(
            filepath,
            map_location=self.device,
            weights_only=True
        )

        self.model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        self.optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )