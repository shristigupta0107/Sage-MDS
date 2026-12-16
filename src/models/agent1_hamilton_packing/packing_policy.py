import torch

class HamiltonPackingPolicy:

    def __init__(self, actor, max_tokens=300):

        self.actor = actor
        self.max_tokens = max_tokens

    def count_tokens(self, sentence):

        return len(sentence.split())

    def select_sentences(
        self,
        state,
        max_tokens=None
    ):

        if max_tokens is None:
            max_tokens = self.max_tokens

        if state.num_sentences == 0:
            return {
                "selected_indices": [],
                "selected_sentences": [],
                "used_tokens": 0
            }

        device = next(self.actor.parameters()).device

        features = state.features.to(device)

        with torch.no_grad():

            scores = self.actor(features)

        ranked_indices = torch.argsort(
            scores,
            descending=True
        ).tolist()

        selected_indices = []
        used_tokens = 0

        for index in ranked_indices:

            sentence = state.sentences[index]

            sentence_tokens = self.count_tokens(sentence)

            if sentence_tokens == 0:
                continue

            if used_tokens + sentence_tokens <= max_tokens:

                selected_indices.append(index)

                used_tokens += sentence_tokens

        # Preserve original document order.
        selected_indices.sort()

        selected_sentences = [
            state.sentences[index]
            for index in selected_indices
        ]

        return {
            "selected_indices": selected_indices,
            "selected_sentences": selected_sentences,
            "used_tokens": used_tokens
        }