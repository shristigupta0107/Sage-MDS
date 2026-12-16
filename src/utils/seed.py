import os
import random

import numpy as np
import torch


def set_seed(seed=42):

    # Python random
    random.seed(seed)

    # NumPy
    np.random.seed(seed)

    # Python hash
    os.environ["PYTHONHASHSEED"] = str(seed)

    # PyTorch CPU
    torch.manual_seed(seed)

    # PyTorch GPU
    if torch.cuda.is_available():

        torch.cuda.manual_seed(seed)

        torch.cuda.manual_seed_all(seed)

    # Deterministic execution
    torch.backends.cudnn.deterministic = True

    torch.backends.cudnn.benchmark = False

    print(f"Random seed set to: {seed}")


if __name__ == "__main__":

    set_seed(42)

    print("Reproducibility configuration completed.")