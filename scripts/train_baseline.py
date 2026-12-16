import torch

from pathlib import Path
from datasets import load_dataset
from transformers import (
    BartForConditionalGeneration,
    BartTokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    DataCollatorForSeq2Seq
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "facebook/bart-large-cnn"

OUTPUT_DIR = PROJECT_ROOT / "outputs" / "baseline_model"


def train_baseline():

    print("Loading tokenizer...")

    tokenizer = BartTokenizer.from_pretrained(MODEL_NAME)

    model = BartForConditionalGeneration.from_pretrained(
        MODEL_NAME
    )

    dataset = load_dataset("multi_news")

    def preprocess(batch):

        inputs = tokenizer(
            batch["document"],
            max_length=1024,
            truncation=True
        )

        labels = tokenizer(
            text_target=batch["summary"],
            max_length=256,
            truncation=True
        )

        inputs["labels"] = labels["input_ids"]

        return inputs

    tokenized_dataset = dataset.map(
        preprocess,
        batched=True,
        remove_columns=dataset["train"].column_names
    )

    data_collator = DataCollatorForSeq2Seq(
        tokenizer=tokenizer,
        model=model
    )

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(OUTPUT_DIR),
        learning_rate=2e-5,
        per_device_train_batch_size=1,
        per_device_eval_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=1,
        fp16=torch.cuda.is_available(),
        eval_strategy="epoch",
        save_strategy="epoch",
        predict_with_generate=True,
        report_to="none"
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tokenized_dataset["train"],
        eval_dataset=tokenized_dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator
    )

    trainer.train()

    trainer.save_model(str(OUTPUT_DIR))
    tokenizer.save_pretrained(str(OUTPUT_DIR))

    print("Baseline training completed!")


if __name__ == "__main__":
    train_baseline()