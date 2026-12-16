import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSeq2SeqLM
)

from .token_generator import TokenGenerator

class BARTSummarizer:

    def __init__(
        self,
        model_name="facebook/bart-large-cnn",
        max_input_length=1024,
        max_output_length=180,
        min_output_length=30,
        num_beams=4,
        device=None
    ):

        self.model_name = model_name

        self.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name
        ).to(self.device)

        self.generator = TokenGenerator(
            model=self.model,
            tokenizer=self.tokenizer,
            max_input_length=max_input_length,
            max_output_length=max_output_length,
            min_output_length=min_output_length,
            num_beams=num_beams
        )

    def generate(self, text):

        return self.generator.generate(text)

    def save(self, directory):

        self.model.save_pretrained(directory)
        self.tokenizer.save_pretrained(directory)

    @classmethod
    def load_local(cls, directory, device=None):

        instance = cls.__new__(cls)

        instance.model_name = directory

        instance.device = device or (
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        instance.tokenizer = AutoTokenizer.from_pretrained(
            directory
        )

        instance.model = AutoModelForSeq2SeqLM.from_pretrained(
            directory
        ).to(instance.device)

        instance.generator = TokenGenerator(
            model=instance.model,
            tokenizer=instance.tokenizer
        )

        return instance