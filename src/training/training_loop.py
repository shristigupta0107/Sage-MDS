import torch
import torch.nn as nn


class TrainingLoop:

    def __init__(
        self,
        model,
        optimizer,
        criterion=None,
        device=None
    ):

        self.device = torch.device(
            device or (
                "cuda" if torch.cuda.is_available() else "cpu"
            )
        )

        self.model = model.to(self.device)

        self.optimizer = optimizer

        self.criterion = criterion or nn.CrossEntropyLoss()

        self.history = {
            "train_loss": [],
            "validation_loss": []
        }

    def train_epoch(self, dataloader):

        self.model.train()

        total_loss = 0.0
        total_samples = 0

        for batch in dataloader:

            inputs = batch["input_ids"].to(self.device)

            labels = batch["labels"].to(self.device)

            attention_mask = batch.get(
                "attention_mask"
            )

            if attention_mask is not None:

                attention_mask = attention_mask.to(
                    self.device
                )

            self.optimizer.zero_grad()

            outputs = self.model(
                input_ids=inputs,
                attention_mask=attention_mask,
                labels=labels
            )

            loss = outputs.loss

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                self.model.parameters(),
                max_norm=1.0
            )

            self.optimizer.step()

            batch_size = inputs.shape[0]

            total_loss += loss.item() * batch_size

            total_samples += batch_size

        average_loss = (
            total_loss / max(total_samples, 1)
        )

        self.history["train_loss"].append(
            average_loss
        )

        return average_loss

    def validate(self, dataloader):

        self.model.eval()

        total_loss = 0.0
        total_samples = 0

        with torch.inference_mode():

            for batch in dataloader:

                inputs = batch["input_ids"].to(
                    self.device
                )

                labels = batch["labels"].to(
                    self.device
                )

                attention_mask = batch.get(
                    "attention_mask"
                )

                if attention_mask is not None:

                    attention_mask = attention_mask.to(
                        self.device
                    )

                outputs = self.model(
                    input_ids=inputs,
                    attention_mask=attention_mask,
                    labels=labels
                )

                batch_size = inputs.shape[0]

                total_loss += (
                    outputs.loss.item() * batch_size
                )

                total_samples += batch_size

        average_loss = (
            total_loss / max(total_samples, 1)
        )

        self.history["validation_loss"].append(
            average_loss
        )

        return average_loss

    def fit(
        self,
        train_loader,
        validation_loader=None,
        epochs=3,
        checkpoint_manager=None
    ):

        for epoch in range(epochs):

            train_loss = self.train_epoch(
                train_loader
            )

            validation_loss = None

            if validation_loader is not None:

                validation_loss = self.validate(
                    validation_loader
                )

            print(
                f"Epoch {epoch + 1}/{epochs} | "
                f"Train Loss: {train_loss:.4f}"
            )

            if validation_loss is not None:

                print(
                    f"Validation Loss: "
                    f"{validation_loss:.4f}"
                )

            if checkpoint_manager is not None:

                score = (
                    -validation_loss
                    if validation_loss is not None
                    else -train_loss
                )

                checkpoint_manager.save_checkpoint(
                    model=self.model,
                    optimizer=self.optimizer,
                    epoch=epoch + 1,
                    score=score
                )

        return self.history