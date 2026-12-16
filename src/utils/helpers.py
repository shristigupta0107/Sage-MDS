import os
import re
import json


def create_directory(path):

    os.makedirs(
        path,
        exist_ok=True
    )

    return path


def split_sentences(text):

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    if not text.strip():
        return []

    sentences = re.split(
        r"(?<=[.!?])\s+",
        text.strip()
    )

    return [
        sentence.strip()
        for sentence in sentences
        if sentence.strip()
    ]


def count_tokens(text):

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    # Whitespace-based approximation, not model tokenization.
    return len(text.split())


def clean_text(text):

    if not isinstance(text, str):
        raise TypeError("Input must be a string.")

    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def save_json(data, filepath):

    directory = os.path.dirname(filepath)

    if directory:
        create_directory(directory)

    with open(
        filepath,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            data,
            file,
            indent=4,
            ensure_ascii=False
        )

    return filepath


def load_json(filepath):

    if not os.path.exists(filepath):

        raise FileNotFoundError(
            f"File not found: {filepath}"
        )

    with open(
        filepath,
        "r",
        encoding="utf-8"
    ) as file:

        return json.load(file)


def file_exists(filepath):

    return os.path.isfile(filepath)


def get_file_size(filepath):

    if not os.path.exists(filepath):

        raise FileNotFoundError(filepath)

    return os.path.getsize(filepath)


def flatten_list(nested_list):

    return [
        item
        for sublist in nested_list
        for item in sublist
    ]


if __name__ == "__main__":

    sample_text = (
        "Artificial Intelligence is growing. "
        "Machine Learning is transforming industries."
    )

    print("Sentences:", split_sentences(sample_text))

    print("Word Count:", count_tokens(sample_text))

    print("Clean Text:", clean_text(sample_text))