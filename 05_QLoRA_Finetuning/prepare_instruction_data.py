import json
import random
from collections import defaultdict
from pathlib import Path

BASE = Path(__file__).resolve().parent.parent

SOURCE = BASE / "03_Instruction_Dataset" / "instruction_dataset.jsonl"
OUTPUT = BASE / "05_QLoRA_Finetuning" / "data"

SYSTEM_MESSAGE = (
    "You are an IT Helpdesk and Infrastructure Troubleshooting Assistant "
    "specializing in Linux, AWS, Kubernetes, Jenkins, CodeBuild, and monitoring. "
    "Give accurate, practical, step-by-step answers. Do not invent commands "
    "or configuration details."
)

SEED = 42


def main():
    records = [
        json.loads(line)
        for line in SOURCE.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    if len(records) < 40:
        raise ValueError(f"Expected at least 40 records, found {len(records)}")

    grouped = defaultdict(list)

    for record in records:
        question = record.get("instruction", "").strip()
        answer = record.get("output", "").strip()
        context = record.get("input", "").strip()

        if not question or not answer:
            raise ValueError("Found an empty instruction or output.")

        user_message = question
        if context:
            user_message += "\n\nAdditional context:\n" + context

        grouped[record.get("category", "uncategorized")].append({
            "messages": [
                {"role": "system", "content": SYSTEM_MESSAGE},
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": answer}
            ]
        })

    random.seed(SEED)

    train, valid, test = [], [], []

    for category_records in grouped.values():
        random.shuffle(category_records)
        n = len(category_records)

        n_test = max(1, round(n * 0.10))
        n_valid = max(1, round(n * 0.10))

        test.extend(category_records[:n_test])
        valid.extend(category_records[n_test:n_test + n_valid])
        train.extend(category_records[n_test + n_valid:])

    for dataset in (train, valid, test):
        random.shuffle(dataset)

    OUTPUT.mkdir(parents=True, exist_ok=True)

    for name, dataset in [
        ("train", train),
        ("valid", valid),
        ("test", test)
    ]:
        path = OUTPUT / f"{name}.jsonl"
        with path.open("w", encoding="utf-8") as f:
            for item in dataset:
                f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print("Instruction dataset preparation complete")
    print(f"Total: {len(records)}")
    print(f"Train: {len(train)}")
    print(f"Validation: {len(valid)}")
    print(f"Test: {len(test)}")
    print(f"Categories: {dict((k, len(v)) for k, v in grouped.items())}")
    print(f"Output: {OUTPUT}")


if __name__ == "__main__":
    main()