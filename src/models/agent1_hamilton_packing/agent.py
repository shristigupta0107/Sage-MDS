import re

import torch
import torch.nn as nn
from torch.distributions import Bernoulli

from .actor import Actor
from .critic import Critic
from .packing_policy import HamiltonPackingPolicy
from .reward import HamiltonPackingReward
from .salience_scorer import SalienceScorer
from .state import PackingState

class HamiltonPackingAgent:

    def __init__(
        self,
        input_dim=5,
        hidden_dim=64,
        learning_rate=1e-3,
        max_tokens=300,
        gamma=0.99,
        device=None
    ):

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.actor = Actor(
            input_dim=input_dim,
            hidden_dim=hidden_dim
        ).to(self.device)

        self.critic = Critic(
            input_dim=input_dim,
            hidden_dim=hidden_dim
        ).to(self.device)

        self.actor_optimizer = torch.optim.Adam(
            self.actor.parameters(),
            lr=learning_rate
        )

        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(),
            lr=learning_rate
        )

        self.policy = HamiltonPackingPolicy(
            self.actor,
            max_tokens=max_tokens
        )

        self.reward_function = HamiltonPackingReward()

        self.salience_scorer = SalienceScorer()

        self.gamma = gamma
        self.max_tokens = max_tokens

    def split_sentences(self, documents):

        if isinstance(documents, str):
            documents = [documents]

        sentences = []
        document_ids = []

        for doc_id, document in enumerate(documents):

            parts = re.split(
                r"(?<=[.!?])\s+",
                document.strip()
            )

            for sentence in parts:

                sentence = sentence.strip()

                if sentence:

                    sentences.append(sentence)
                    document_ids.append(doc_id)

        return sentences, document_ids

    def build_state(self, documents):

        sentences, document_ids = self.split_sentences(
            documents
        )

        if not sentences:

            return PackingState(
                sentences=[],
                features=torch.empty((0, 5))
            )

        salience_scores = self.salience_scorer.score(
            sentences
        )

        max_length = max(
            len(sentence.split())
            for sentence in sentences
        )

        number_of_documents = max(
            len(set(document_ids)), 1
        )

        features = []

        previous_words = set()

        for index, sentence in enumerate(sentences):

            words = set(
                self.salience_scorer.tokenize(sentence)
            )

            # Position feature
            position_score = 1.0 / (index + 1)

            # Sentence length feature
            length_score = (
                len(sentence.split()) / max_length
            )

            # Novelty feature
            if words:
                novelty_score = (
                    len(words - previous_words) / len(words)
                )
            else:
                novelty_score = 0.0

            # Document diversity feature
            diversity_score = (
                (document_ids[index] + 1)
                / number_of_documents
            )

            features.append([
                salience_scores[index],
                position_score,
                length_score,
                novelty_score,
                diversity_score
            ])

            previous_words.update(words)

        feature_tensor = torch.tensor(
            features,
            dtype=torch.float32
        )

        return PackingState(
            sentences=sentences,
            features=feature_tensor
        )

    def select_action(self, state):

        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():

            logits = self.actor(state)

            probability = torch.sigmoid(logits)

            action = Bernoulli(
                probs=probability
            ).sample()

        return int(action.item())

    def pack(self, documents):

        state = self.build_state(documents)

        result = self.policy.select_sentences(
            state,
            self.max_tokens
        )

        reward_details = self.reward_function.calculate_reward(
            documents,
            result["selected_sentences"],
            self.max_tokens
        )

        return {
            "summary_context": " ".join(
                result["selected_sentences"]
            ),
            "selected_sentences": result["selected_sentences"],
            "selected_indices": result["selected_indices"],
            "used_tokens": result["used_tokens"],
            "reward_details": reward_details,
            "state": state
        }

    def update(
        self,
        state,
        action,
        reward,
        next_state,
        done
    ):

        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).reshape(-1)

        next_state = torch.as_tensor(
            next_state,
            dtype=torch.float32,
            device=self.device
        ).reshape(-1)

        action = torch.tensor(
            float(action),
            dtype=torch.float32,
            device=self.device
        )

        reward = torch.tensor(
            float(reward),
            dtype=torch.float32,
            device=self.device
        )

        with torch.no_grad():

            next_value = self.critic(next_state)

            target = reward + (
                self.gamma * next_value * (1.0 - float(done))
            )

        current_value = self.critic(state)

        advantage = target - current_value

        logits = self.actor(state)

        distribution = Bernoulli(logits=logits)

        log_probability = distribution.log_prob(action)

        actor_loss = -(
            log_probability * advantage.detach()
        )

        critic_loss = nn.functional.mse_loss(
            current_value,
            target
        )

        self.actor_optimizer.zero_grad()

        actor_loss.backward()

        self.actor_optimizer.step()

        self.critic_optimizer.zero_grad()

        critic_loss.backward()

        self.critic_optimizer.step()

        return {
            "actor_loss": float(actor_loss.detach().item()),
            "critic_loss": float(critic_loss.detach().item()),
            "advantage": float(advantage.detach().item())
        }

    def save_checkpoint(self, filepath):

        torch.save(
            {
                "actor": self.actor.state_dict(),
                "critic": self.critic.state_dict(),
                "actor_optimizer": self.actor_optimizer.state_dict(),
                "critic_optimizer": self.critic_optimizer.state_dict()
            },
            filepath
        )

    def load_checkpoint(self, filepath):

        checkpoint = torch.load(
            filepath,
            map_location=self.device,
            weights_only=True
        )

        self.actor.load_state_dict(checkpoint["actor"])

        self.critic.load_state_dict(checkpoint["critic"])

        self.actor_optimizer.load_state_dict(
            checkpoint["actor_optimizer"]
        )

        self.critic_optimizer.load_state_dict(
            checkpoint["critic_optimizer"]
        )

if __name__ == "__main__":

    agent = HamiltonPackingAgent(
        max_tokens=100
    )

    documents = [
        "Artificial intelligence is transforming healthcare. "
        "Machine learning helps doctors identify diseases.",

        "AI systems are increasingly used in medical diagnosis. "
        "Deep learning can analyze medical images."
    ]

    result = agent.pack(documents)

    print("\nSelected Sentences:")

    for sentence in result["selected_sentences"]:
        print("-", sentence)

    print("\nReward Details:")
    print(result["reward_details"])

    print("\nUsed Tokens:")
    print(result["used_tokens"])