import torch


def get_device():

    if torch.cuda.is_available():

        device = torch.device("cuda")

        print("CUDA GPU detected.")

        print(
            "GPU Name:",
            torch.cuda.get_device_name(0)
        )

        return device

    print("CUDA unavailable. Using CPU.")

    return torch.device("cpu")


def get_device_info():

    info = {
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "cuda_available": torch.cuda.is_available()
    }

    if torch.cuda.is_available():

        info["gpu_name"] = (
            torch.cuda.get_device_name(0)
        )

        info["gpu_count"] = (
            torch.cuda.device_count()
        )

        info["total_gpu_memory_gb"] = round(
            torch.cuda.get_device_properties(0).total_memory
            / (1024 ** 3),
            2
        )

        info["allocated_memory_gb"] = round(
            torch.cuda.memory_allocated(0)
            / (1024 ** 3),
            2
        )

    return info


def clear_gpu_memory():

    if torch.cuda.is_available():

        torch.cuda.empty_cache()

        print("GPU cache cleared.")


if __name__ == "__main__":

    device = get_device()

    print("\nDevice:", device)

    print("\nDevice Information:")

    for key, value in get_device_info().items():

        print(f"{key}: {value}")