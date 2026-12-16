import os
import torch


def save_checkpoint(
    model,
    filepath,
    optimizer=None,
    epoch=None,
    metrics=None
):

    directory = os.path.dirname(filepath)

    if directory:

        os.makedirs(
            directory,
            exist_ok=True
        )

    checkpoint = {

        "model_state_dict": model.state_dict(),

        "epoch": epoch,

        "metrics": metrics or {}

    }

    if optimizer is not None:

        checkpoint["optimizer_state_dict"] = (
            optimizer.state_dict()
        )

    torch.save(
        checkpoint,
        filepath
    )

    return filepath


def load_checkpoint(
    model,
    filepath,
    optimizer=None,
    device="cpu"
):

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

    return {
        "epoch": checkpoint.get("epoch"),
        "metrics": checkpoint.get("metrics", {})
    }


def checkpoint_exists(filepath):

    return os.path.isfile(filepath)


def get_latest_checkpoint(directory):

    if not os.path.isdir(directory):

        return None

    checkpoint_files = [

        os.path.join(directory, filename)

        for filename in os.listdir(directory)

        if filename.endswith(".pt")
        or filename.endswith(".pth")

    ]

    if not checkpoint_files:

        return None

    return max(
        checkpoint_files,
        key=os.path.getmtime
    )


if __name__ == "__main__":

    print("Checkpoint utility initialized.")

    checkpoint_directory = "checkpoints/agent1"

    print(
        "Latest checkpoint:",
        get_latest_checkpoint(checkpoint_directory)
    )