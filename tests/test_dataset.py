import pytest
import torch

from src.data.dataset import SAGEMDSDataCollator

class DummyTokenizer:
    """
    Lightweight tokenizer for testing the data collator.
    No external model download is required.
    """

    pad_token_id = 0

    def __call__(
        self,
        texts,
        max_length=128,
        padding=True,
        truncation=True,
        return_tensors="pt"
    ):
        encoded = []

        for text in texts:
            tokens = [ord(char) % 100 + 1 for char in text[:max_length]]
            encoded.append(tokens)

        max_len = max(len(item) for item in encoded)

        input_ids = []
        attention_mask = []

        for item in encoded:
            padding_length = max_len - len(item)

            input_ids.append(
                item + [self.pad_token_id] * padding_length
            )

            attention_mask.append(
                [1] * len(item) + [0] * padding_length
            )

        return {
            "input_ids": torch.tensor(input_ids),
            "attention_mask": torch.tensor(attention_mask)
        }

def test_dataset_collator_initialization():
    tokenizer = DummyTokenizer()

    collator = SAGEMDSDataCollator(
        tokenizer=tokenizer,
        max_source_length=128,
        max_target_length=64
    )

    assert collator is not None

def test_dataset_collator_output():
    tokenizer = DummyTokenizer()

    collator = SAGEMDSDataCollator(
        tokenizer=tokenizer,
        max_source_length=128,
        max_target_length=64
    )

    batch = [
        {
            "document": "Artificial intelligence is useful.",
            "summary": "AI is useful."
        },
        {
            "document": "Machine learning supports healthcare.",
            "summary": "ML supports healthcare."
        }
    ]

    result = collator(batch)

    assert "input_ids" in result
    assert "attention_mask" in result
    assert "labels" in result

    assert result["input_ids"].shape[0] == 2
    assert result["labels"].shape[0] == 2

def test_dataset_labels_padding():
    tokenizer = DummyTokenizer()

    collator = SAGEMDSDataCollator(
        tokenizer=tokenizer
    )

    batch = [
        {
            "document": "Short document.",
            "summary": "Short summary."
        },
        {
            "document": "A longer document for testing padding.",
            "summary": "A longer summary for testing."
        }
    ]

    result = collator(batch)

    assert isinstance(result["labels"], torch.Tensor)