import json
import shutil
from pathlib import Path
from datetime import datetime

ROOT = Path(__file__).resolve().parent.parent

ORIGINAL = ROOT / "03_Instruction_Dataset/instruction_dataset.jsonl"
ORIGINAL_SAMPLE = ROOT / "06_Model_Evaluation/manual_review_sample.jsonl"
CORRECTED_SAMPLE = ROOT / "06_Model_Evaluation/manual_review_sample_corrected.jsonl"

BACKUP = ROOT / "03_Instruction_Dataset/instruction_dataset_backup.jsonl"

def load_jsonl(path):
    with path.open("r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]

def write_jsonl(path, records):
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")

# Check input files
for path in [ORIGINAL, ORIGINAL_SAMPLE, CORRECTED_SAMPLE]:
    if not path.exists():
        raise FileNotFoundError(f"Missing file: {path}")

original_records = load_jsonl(ORIGINAL)
old_sample = load_jsonl(ORIGINAL_SAMPLE)
corrected_sample = load_jsonl(CORRECTED_SAMPLE)

if len(old_sample) != 15 or len(corrected_sample) != 15:
    raise ValueError("Expected exactly 15 original and corrected sample records.")

if len(original_records) != 50:
    raise ValueError(
        f"Expected 50 original records, found {len(original_records)}. "
        "Check the source dataset before merging."
    )

# Map original sample instructions to their positions in the full dataset
positions = {}
for index, record in enumerate(original_records):
    instruction = record["instruction"]
    if instruction in positions:
        raise ValueError(f"Duplicate original instruction: {instruction}")
    positions[instruction] = index

# Match each original sampled record to the full dataset
replacement_map = {}

for old, corrected in zip(old_sample, corrected_sample):
    old_instruction = old["instruction"]

    if old_instruction not in positions:
        raise ValueError(
            "Could not find original sample record in the 50-record dataset:\n"
            + old_instruction
        )

    index = positions[old_instruction]

    if index in replacement_map:
        raise ValueError(f"Two sample records map to dataset position {index}")

    replacement_map[index] = corrected

# Confirm that all sampled records are mapped
if len(replacement_map) != 15:
    raise ValueError("Not all 15 records were mapped.")

# Create backup before modifying the original
if BACKUP.exists():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup = BACKUP.with_name(
        f"instruction_dataset_backup_{timestamp}.jsonl"
    )
else:
    backup = BACKUP

shutil.copy2(ORIGINAL, backup)
print(f"Backup created: {backup}")

# Apply replacements
merged_records = original_records.copy()

for index, corrected in replacement_map.items():
    merged_records[index] = corrected

# Final structural check
if len(merged_records) != 50:
    raise ValueError("Merged dataset does not contain 50 records.")

write_jsonl(ORIGINAL, merged_records)

print("\nMerge completed successfully.")
print("Original records:", len(original_records))
print("Corrected records:", len(replacement_map))
print("Unchanged records:", len(merged_records) - len(replacement_map))
print("Final records:", len(merged_records))
print("Updated dataset:", ORIGINAL)