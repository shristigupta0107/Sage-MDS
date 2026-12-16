import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from .training_loop import TrainingLoop
from .checkpoint_manager import CheckpointManager


class SupervisedFineTuning:

    def __init__(
        self,
        model_name="facebook/bart-large-cnn",
        learning_rate=2e-5,
        checkpoint_dir="checkpoints/supervised",
        device=None
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name
        ).to(self.device)

        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=learning_rate
        )

        self.loop = TrainingLoop(
            model=self.model,
            optimizer=self.optimizer,
            device=self.device
        )

        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir
        )

    def tokenize_data(
        self,
        documents,
        summaries,
        max_input_length=1024,
        max_target_length=180
    ):

        if len(documents) != len(summaries):

            raise ValueError(
                "Documents and summaries must have equal length."
            )

        inputs = self.tokenizer(
            documents,
            max_length=max_input_length,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        targets = self.tokenizer(
            text_target=summaries,
            max_length=max_target_length,
            truncation=True,
            padding=True,
            return_tensors="pt"
        )

        labels = targets["input_ids"]

        labels[
            labels == self.tokenizer.pad_token_id
        ] = -100

        return {
            "input_ids": inputs["input_ids"],
            "attention_mask": inputs["attention_mask"],
            "labels": labels
        }

    def train(
        self,
        train_loader,
        validation_loader=None,
        epochs=3
    ):

        return self.loop.fit(
            train_loader=train_loader,
            validation_loader=validation_loader,
            epochs=epochs,
            checkpoint_manager=self.checkpoint_manager
        )

    def save_model(self, directory):

        self.model.save_pretrained(directory)

        self.tokenizer.save_pretrained(directory)

    def load_checkpoint(self, filepath=None):

        return self.checkpoint_manager.load_checkpoint(
            self.model,
            self.optimizer,
            filepath,
            self.device
        )