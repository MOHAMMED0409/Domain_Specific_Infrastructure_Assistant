import json
import random
from collections import defaultdict, Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
SOURCE = ROOT / "03_Instruction_Dataset/instruction_dataset.jsonl"
OUTPUT = ROOT / "05_Instruction_Finetuning/mlx_instruction_data_v1"

SEED = 20261218
VALIDATION_RATIO = 0.20

random.seed(SEED)
OUTPUT.mkdir(parents=True, exist_ok=True)

records = []
with SOURCE.open(encoding="utf-8") as f:
    for line_number, line in enumerate(f, start=1):
        if not line.strip():
            continue
        record = json.loads(line)

        for field in ("instruction", "output", "category"):
            if not isinstance(record.get(field), str) or not record[field].strip():
                raise ValueError(
                    f"Invalid {field} in source record {line_number}"
                )

        instruction = record["instruction"].strip()
        user_input = record.get("input", "").strip()
        answer = record["output"].strip()

        text = (
            "### Instruction:\n"
            + instruction
            + "\n\n"
        )

        if user_input:
            text += "### Input:\n" + user_input + "\n\n"

        text += "### Response:\n" + answer

        records.append({
            "text": text,
            "category": record["category"].strip().lower(),
            "source_document": record.get("source_document", ""),
            "source_page": record.get("source_page", ""),
            "instruction": instruction,
        })

if len(records) != 50:
    raise ValueError(f"Expected 50 records, found {len(records)}")

groups = defaultdict(list)
for record in records:
    groups[record["category"]].append(record)

train, valid = [], []

for category in sorted(groups):
    items = groups[category][:]
    random.shuffle(items)

    validation_count = max(
        1, round(len(items) * VALIDATION_RATIO)
    )

    valid.extend(items[:validation_count])
    train.extend(items[validation_count:])

random.shuffle(train)
random.shuffle(valid)

def write_jsonl(filename, items):
    with (OUTPUT / filename).open("w", encoding="utf-8") as f:
        for item in items:
            f.write(json.dumps(
                {"text": item["text"]},
                ensure_ascii=False
            ) + "\n")

write_jsonl("train.jsonl", train)
write_jsonl("valid.jsonl", valid)

# Keep source references separately for assignment traceability.
with (OUTPUT / "source_manifest.jsonl").open(
    "w", encoding="utf-8"
) as f:
    for split_name, items in (("train", train), ("valid", valid)):
        for item in items:
            f.write(json.dumps({
                "split": split_name,
                "category": item["category"],
                "source_document": item["source_document"],
                "source_page": item["source_page"],
                "instruction": item["instruction"],
            }, ensure_ascii=False) + "\n")

print("Instruction dataset preparation completed.")
print("Total records:", len(records))
print("Training records:", len(train))
print("Validation records:", len(valid))
print("Training categories:", dict(Counter(x["category"] for x in train)))
print("Validation categories:", dict(Counter(x["category"] for x in valid)))
print("Output:", OUTPUT)
