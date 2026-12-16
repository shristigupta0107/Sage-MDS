from datasets import load_dataset
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data" / "raw"

def download_dataset():
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Downloading Multi-News dataset...")

    dataset = load_dataset("multi_news")

    for split in dataset.keys():
        output_file = DATA_DIR / f"{split}.csv"

        dataset[split].to_csv(
            str(output_file),
            index=False
        )

        print(f"{split} saved: {output_file}")

    print("Dataset downloaded successfully!")

if __name__ == "__main__":
    download_dataset()