import json
import random
from pathlib import Path

import numpy as np
from transformers import AutoTokenizer

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

CORPUS_FILE = (
    BASE_DIR / "02_Preprocessed_Data" / "cleaned_corpus.txt"
)

OUTPUT_DIR = BASE_DIR / "04_Continual_Pretraining" / "data"

SEQUENCE_LENGTH = 512
VALIDATION_RATIO = 0.05
RANDOM_SEED = 42


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("CORPUS TOKENIZATION")
    print("=" * 60)

    print(f"Loading tokenizer: {MODEL_NAME}")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

    print(f"Reading corpus: {CORPUS_FILE}")
    text = CORPUS_FILE.read_text(encoding="utf-8")

    if not text.strip():
        raise ValueError("The cleaned corpus is empty.")

    print(f"Corpus characters: {len(text):,}")

    print("Tokenizing corpus...")
    token_ids = tokenizer.encode(
        text,
        add_special_tokens=False
    )

    # Append end-of-sequence token.
    if tokenizer.eos_token_id is not None:
        token_ids.append(tokenizer.eos_token_id)

    total_tokens = len(token_ids)
    usable_tokens = (total_tokens // SEQUENCE_LENGTH) * SEQUENCE_LENGTH

    if usable_tokens < SEQUENCE_LENGTH * 10:
        raise ValueError("Not enough tokens to create training sequences.")

    # Discard only the incomplete final sequence.
    token_ids = token_ids[:usable_tokens]

    # Convert into fixed-length training sequences.
    token_array = np.asarray(token_ids, dtype=np.uint32)
    sequences = token_array.reshape(-1, SEQUENCE_LENGTH)

    # Shuffle sequences reproducibly before splitting.
    rng = np.random.default_rng(RANDOM_SEED)
    indices = rng.permutation(len(sequences))
    sequences = sequences[indices]

    validation_count = max(
        1,
        int(len(sequences) * VALIDATION_RATIO)
    )

    validation_data = sequences[:validation_count]
    training_data = sequences[validation_count:]

    train_path = OUTPUT_DIR / "train.npy"
    validation_path = OUTPUT_DIR / "validation.npy"

    np.save(train_path, training_data)
    np.save(validation_path, validation_data)

    report = {
        "model": MODEL_NAME,
        "corpus_characters": len(text),
        "total_tokens_before_trimming": total_tokens,
        "sequence_length": SEQUENCE_LENGTH,
        "total_sequences": len(sequences),
        "training_sequences": len(training_data),
        "validation_sequences": len(validation_data),
        "training_tokens": int(training_data.size),
        "validation_tokens": int(validation_data.size),
        "training_file": str(train_path),
        "validation_file": str(validation_path)
    }

    report_path = OUTPUT_DIR / "tokenization_report.json"
    report_path.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nTOKENIZATION SUMMARY")
    print("-" * 60)
    print(f"Total tokens: {total_tokens:,}")
    print(f"Sequence length: {SEQUENCE_LENGTH}")
    print(f"Training sequences: {len(training_data):,}")
    print(f"Validation sequences: {len(validation_data):,}")
    print(f"Training tokens: {training_data.size:,}")
    print(f"Validation tokens: {validation_data.size:,}")

    print("\nGenerated files:")
    print(train_path)
    print(validation_path)
    print(report_path)


if __name__ == "__main__":
    main()