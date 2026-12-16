"""
SAGE-MDS BERT Encoder

Generates contextual embeddings using BERT.

Features:
- Pretrained BERT tokenizer and encoder
- Sentence and document encoding
- Mean pooling
- Attention-mask-aware pooling
- GPU/CPU support
- Batch processing
- D-drive model caching
"""

import logging
from pathlib import Path
from typing import List, Union

import torch
import torch.nn.functional as F

from transformers import AutoTokenizer, AutoModel


logger = logging.getLogger(__name__)


PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_CACHE = PROJECT_ROOT / "checkpoints" / "pretrained"

DEFAULT_MODEL = "bert-base-uncased"


class BERTEncoder:
    """
    BERT-based encoder for SAGE-MDS.

    Converts text into contextual vector representations.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_MODEL,
        device: str = "auto",
        max_length: int = 512,
        batch_size: int = 4,
        normalize_embeddings: bool = True
    ):

        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = batch_size
        self.normalize_embeddings = normalize_embeddings

        MODEL_CACHE.mkdir(
            parents=True,
            exist_ok=True
        )

        # Device selection
        if device == "auto":

            self.device = torch.device(
                "cuda" if torch.cuda.is_available()
                else "cpu"
            )

        else:

            self.device = torch.device(device)

        if self.device.type == "cuda":
            logger.info(
                "Using GPU: %s",
                torch.cuda.get_device_name(0)
            )
        else:
            logger.info("Using CPU")

        logger.info(
            "Loading BERT model: %s",
            self.model_name
        )

        # Load tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_name,
            cache_dir=str(MODEL_CACHE)
        )

        # Load pretrained model
        self.model = AutoModel.from_pretrained(
            self.model_name,
            cache_dir=str(MODEL_CACHE)
        )

        self.model.to(self.device)
        self.model.eval()

        self.embedding_dimension = (
            self.model.config.hidden_size
        )

        logger.info(
            "BERT Encoder initialized. Embedding dimension: %d",
            self.embedding_dimension
        )

    @torch.inference_mode()
    def _encode_batch(
        self,
        texts: List[str]
    ) -> torch.Tensor:
        """
        Generate embeddings for one batch.

        Uses attention-mask-aware mean pooling.
        """

        encoded = self.tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt"
        )

        encoded = {
            key: value.to(self.device)
            for key, value in encoded.items()
        }

        outputs = self.model(**encoded)

        token_embeddings = outputs.last_hidden_state

        attention_mask = (
            encoded["attention_mask"]
            .unsqueeze(-1)
            .to(token_embeddings.dtype)
        )

        # Mean pooling
        sum_embeddings = (
            token_embeddings * attention_mask
        ).sum(dim=1)

        token_counts = attention_mask.sum(
            dim=1
        ).clamp(min=1)

        sentence_embeddings = (
            sum_embeddings / token_counts
        )

        # Optional L2 normalization
        if self.normalize_embeddings:

            sentence_embeddings = F.normalize(
                sentence_embeddings,
                p=2,
                dim=1
            )

        return sentence_embeddings.cpu()

    def encode(
        self,
        texts: Union[str, List[str]]
    ) -> torch.Tensor:
        """
        Encode one text or multiple texts.

        Returns:
            Tensor of shape:

            Single text:
                (768,)

            Multiple texts:
                (number_of_texts, 768)
        """

        single_input = isinstance(texts, str)

        if single_input:
            texts = [texts]

        if not isinstance(texts, list):
            raise TypeError(
                "Input must be a string or list of strings."
            )

        if not texts:
            return torch.empty(
                (0, self.embedding_dimension)
            )

        if not all(
            isinstance(text, str)
            for text in texts
        ):
            raise TypeError(
                "Every input item must be a string."
            )

        if any(not text.strip() for text in texts):
            raise ValueError(
                "Input contains empty text. "
                "Remove empty strings before encoding."
            )

        all_embeddings = []

        # Batch processing
        for start in range(
            0,
            len(texts),
            self.batch_size
        ):

            batch_texts = texts[
                start:start + self.batch_size
            ]

            batch_embeddings = self._encode_batch(
                batch_texts
            )

            all_embeddings.append(
                batch_embeddings
            )

        embeddings = torch.cat(
            all_embeddings,
            dim=0
        )

        if single_input:
            return embeddings[0]

        return embeddings

    def encode_sentences(
        self,
        sentences: List[str]
    ) -> torch.Tensor:
        """Generate embeddings for individual sentences."""

        return self.encode(sentences)

    def encode_documents(
        self,
        documents: List[str]
    ) -> torch.Tensor:
        """Generate embeddings for documents."""

        return self.encode(documents)


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO,
        format="%(levelname)s | %(message)s"
    )

    print("\nSAGE-MDS BERT ENCODER TEST")
    print("-" * 45)

    encoder = BERTEncoder(
        model_name="bert-base-uncased",
        device="auto",
        batch_size=2
    )

    sample_sentences = [
        "Artificial Intelligence is transforming technology.",
        "Machine Learning is a branch of Artificial Intelligence.",
        "The weather is pleasant today."
    ]

    embeddings = encoder.encode_sentences(
        sample_sentences
    )

    print("Embedding shape:", embeddings.shape)

    print(
        "Embedding dimension:",
        encoder.embedding_dimension
    )

    print(
        "Device:",
        encoder.device
    )

    print("\nBERT encoding completed successfully!")