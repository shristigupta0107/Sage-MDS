import torch

class TokenGenerator:

    def __init__(
        self,
        model,
        tokenizer,
        max_input_length=1024,
        max_output_length=180,
        min_output_length=30,
        num_beams=4
    ):

        self.model = model
        self.tokenizer = tokenizer

        self.max_input_length = max_input_length
        self.max_output_length = max_output_length
        self.min_output_length = min_output_length
        self.num_beams = num_beams

        self.device = next(model.parameters()).device

    def tokenize(self, text):

        return self.tokenizer(
            text,
            max_length=self.max_input_length,
            truncation=True,
            padding=True,
            return_tensors="pt"
        ).to(self.device)

    def generate(self, text):

        if not isinstance(text, str) or not text.strip():
            raise ValueError("Input text cannot be empty.")

        inputs = self.tokenize(text)

        self.model.eval()

        with torch.inference_mode():

            output_ids = self.model.generate(
                **inputs,
                max_length=self.max_output_length,
                min_length=min(
                    self.min_output_length,
                    self.max_output_length
                ),
                num_beams=self.num_beams,
                early_stopping=True,
                no_repeat_ngram_size=3,
                length_penalty=1.0
            )

        summary = self.tokenizer.decode(
            output_ids[0],
            skip_special_tokens=True,
            clean_up_tokenization_spaces=True
        )

        return summary.strip()