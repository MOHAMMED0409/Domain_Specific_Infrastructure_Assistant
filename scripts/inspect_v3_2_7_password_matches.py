import json
from pathlib import Path
from getpass import getpass

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"

# Enter the known example password without displaying it.
needle = getpass("Enter the known example password to search for: ")

for filename in ("train.jsonl", "valid.jsonl"):
    data_path = DATA_DIR / filename
    manifest_path = DATA_DIR / "source_manifest.jsonl"

    records = [
        json.loads(line)
        for line in data_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    manifest = [
        json.loads(line)
        for line in manifest_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    split_manifest = [
        item for item in manifest
        if item["split"] == filename.replace(".jsonl", "")
    ]

    print(f"\n===== {filename} =====")
    matches = 0

    for index, record in enumerate(records):
        text = record.get("text", "")

        if needle in text:
            matches += 1
            metadata = split_manifest[index]

            print(f"\nMatch {matches}")
            print("Record index:", index + 1)
            print("Source:", metadata["source"])
            print("Page:", metadata["page"])
            print("Token count:", metadata["token_count"])
            print("Text SHA256:", metadata["text_sha256"])

            # Show context without printing the password itself.
            position = text.find(needle)
            start = max(0, position - 100)
            end = min(len(text), position + len(needle) + 100)

            context = text[start:end].replace(needle, "[MATCH REDACTED]")
            print("Context:", context)

    print("Total matches:", matches)
