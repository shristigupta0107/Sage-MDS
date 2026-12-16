import os
import torch


class CheckpointManager:

    def __init__(self, checkpoint_dir):

        self.checkpoint_dir = checkpoint_dir

        os.makedirs(
            checkpoint_dir,
            exist_ok=True
        )

        self.latest_path = os.path.join(
            checkpoint_dir,
            "latest_checkpoint.pt"
        )

        self.best_path = os.path.join(
            checkpoint_dir,
            "best_model.pt"
        )

        self.best_score = float("-inf")

    def save_checkpoint(
        self,
        model,
        optimizer=None,
        epoch=0,
        score=None,
        extra_data=None
    ):

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "epoch": epoch,
            "score": score,
            "extra_data": extra_data or {}
        }

        if optimizer is not None:

            checkpoint["optimizer_state_dict"] = (
                optimizer.state_dict()
            )

        torch.save(
            checkpoint,
            self.latest_path
        )

        if score is not None and score > self.best_score:

            self.best_score = score

            torch.save(
                checkpoint,
                self.best_path
            )

        return self.latest_path

    def load_checkpoint(
        self,
        model,
        optimizer=None,
        filepath=None,
        device="cpu"
    ):

        filepath = filepath or self.latest_path

        if not os.path.exists(filepath):

            raise FileNotFoundError(
                f"Checkpoint not found: {filepath}"
            )

        checkpoint = torch.load(
            filepath,
            map_location=device,
            weights_only=True
        )

        model.load_state_dict(
            checkpoint["model_state_dict"]
        )

        if (
            optimizer is not None
            and "optimizer_state_dict" in checkpoint
        ):

            optimizer.load_state_dict(
                checkpoint["optimizer_state_dict"]
            )

        if checkpoint.get("score") is not None:

            self.best_score = max(
                self.best_score,
                checkpoint["score"]
            )

        return {
            "epoch": checkpoint.get("epoch", 0),
            "score": checkpoint.get("score"),
            "extra_data": checkpoint.get("extra_data", {})
        }

    def checkpoint_exists(self):

        return os.path.exists(self.latest_path)

    def best_checkpoint_exists(self):

        return os.path.exists(self.best_path)