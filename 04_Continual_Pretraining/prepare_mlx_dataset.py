import json
import random
import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

CORPUS_FILE = (
    BASE_DIR / "02_Preprocessed_Data" / "cleaned_corpus.txt"
)

OUTPUT_DIR = BASE_DIR / "04_Continual_Pretraining" / "mlx_data"

TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VALIDATION_FILE = OUTPUT_DIR / "valid.jsonl"

CHUNK_WORDS = 350
VALIDATION_RATIO = 0.05
MIN_WORDS = 80
RANDOM_SEED = 42


def clean_text(text):
    text = re.sub(r"===== PAGE \d+ =====", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_into_chunks(text):
    words = text.split()
    chunks = []

    for start in range(0, len(words), CHUNK_WORDS):
        chunk = " ".join(words[start:start + CHUNK_WORDS])

        if len(chunk.split()) >= MIN_WORDS:
            chunks.append(chunk)

    return chunks


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Reading cleaned corpus...")
    text = CORPUS_FILE.read_text(encoding="utf-8")

    text = clean_text(text)

    print("Splitting corpus into text chunks...")
    chunks = split_into_chunks(text)

    if len(chunks) < 10:
        raise ValueError("Not enough text chunks for training.")

    random.seed(RANDOM_SEED)
    random.shuffle(chunks)

    validation_count = max(
        1,
        int(len(chunks) * VALIDATION_RATIO)
    )

    validation_chunks = chunks[:validation_count]
    training_chunks = chunks[validation_count:]

    def write_jsonl(path, records):
        with path.open("w", encoding="utf-8") as file:
            for chunk in records:
                file.write(
                    json.dumps(
                        {"text": chunk},
                        ensure_ascii=False
                    ) + "\n"
                )

    write_jsonl(TRAIN_FILE, training_chunks)
    write_jsonl(VALIDATION_FILE, validation_chunks)

    report = {
        "total_chunks": len(chunks),
        "training_chunks": len(training_chunks),
        "validation_chunks": len(validation_chunks),
        "chunk_words": CHUNK_WORDS,
        "minimum_words": MIN_WORDS,
        "validation_ratio": VALIDATION_RATIO,
        "training_file": str(TRAIN_FILE),
        "validation_file": str(VALIDATION_FILE)
    }

    report_file = OUTPUT_DIR / "dataset_report.json"
    report_file.write_text(
        json.dumps(report, indent=4),
        encoding="utf-8"
    )

    print("\nDATASET PREPARATION SUMMARY")
    print("=" * 50)
    print(f"Total chunks: {len(chunks)}")
    print(f"Training chunks: {len(training_chunks)}")
    print(f"Validation chunks: {len(validation_chunks)}")
    print(f"Training file: {TRAIN_FILE}")
    print(f"Validation file: {VALIDATION_FILE}")
    print(f"Report: {report_file}")


if __name__ == "__main__":
    main()