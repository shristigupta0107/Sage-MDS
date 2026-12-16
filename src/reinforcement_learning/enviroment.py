import torch


class SAGEMDSEnvironment:

    def __init__(
        self,
        sentences,
        features,
        source_documents,
        max_tokens=300,
        reward_function=None
    ):

        self.sentences = sentences
        self.features = torch.as_tensor(
            features,
            dtype=torch.float32
        )

        self.source_documents = source_documents
        self.max_tokens = max_tokens
        self.reward_function = reward_function

        if self.features.ndim != 2:
            raise ValueError("Features must be a 2D tensor.")

        if len(self.sentences) != self.features.shape[0]:
            raise ValueError("Sentence and feature counts must match.")

        self.reset()

    def reset(self):

        self.current_index = 0
        self.selected_sentences = []
        self.selected_indices = []
        self.used_tokens = 0
        self.done = False

        return self.get_state()

    def get_state(self):

        if self.current_index >= len(self.sentences):
            return torch.zeros(
                self.features.shape[1],
                dtype=torch.float32
            )

        return self.features[self.current_index]

    def count_tokens(self, sentence):

        return len(sentence.split())

    def step(self, action):

        if self.done:
            raise RuntimeError("Episode has already finished.")

        if action not in (0, 1):
            raise ValueError("Action must be 0 or 1.")

        sentence = self.sentences[self.current_index]

        sentence_tokens = self.count_tokens(sentence)

        reward = 0.0

        if action == 1:

            if self.used_tokens + sentence_tokens <= self.max_tokens:

                self.selected_sentences.append(sentence)

                self.selected_indices.append(
                    self.current_index
                )

                self.used_tokens += sentence_tokens

            else:

                reward = -0.2

        self.current_index += 1

        self.done = (
            self.current_index >= len(self.sentences)
        )

        if self.done and self.reward_function is not None:

            reward_details = self.reward_function.calculate(
                source_documents=self.source_documents,
                selected_sentences=self.selected_sentences,
                max_tokens=self.max_tokens
            )

            reward += reward_details["total_reward"]

        next_state = self.get_state()

        info = {
            "selected_sentences": self.selected_sentences,
            "used_tokens": self.used_tokens,
            "selected_indices": self.selected_indices
        }

        return next_state, float(reward), self.done, info

    def get_selected_sentences(self):

        return list(self.selected_sentences)