import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from .training_loop import TrainingLoop
from .checkpoint_manager import CheckpointManager


class Pretraining:

    def __init__(
        self,
        model_name="facebook/bart-large-cnn",
        learning_rate=2e-5,
        checkpoint_dir="checkpoints/pretrained",
        device=None
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.model_name = model_name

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

        self.training_loop = TrainingLoop(
            model=self.model,
            optimizer=self.optimizer,
            device=self.device
        )

        self.checkpoint_manager = CheckpointManager(
            checkpoint_dir
        )

    def prepare_text(self, documents):

        if isinstance(documents, str):
            documents = [documents]

        return [
            document.strip()
            for document in documents
            if document and document.strip()
        ]

    def train(
        self,
        train_loader,
        validation_loader=None,
        epochs=3
    ):

        return self.training_loop.fit(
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
            model=self.model,
            optimizer=self.optimizer,
            filepath=filepath,
            device=self.device
        )