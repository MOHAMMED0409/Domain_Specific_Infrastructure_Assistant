import json
import re
from pathlib import Path
from collections import Counter

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"

TOC_PATTERN = re.compile(
    r"\.{8,}\s*\d{1,5}"
)

counts = Counter()
examples = []

for split in ("train", "valid"):
    path = DATA / f"{split}.jsonl"

    with path.open(encoding="utf-8") as f:
        for index, line in enumerate(f, 1):
            record = json.loads(line)
            text = record["text"]

            matches = TOC_PATTERN.findall(text)

            if matches:
                counts[split] += 1

                if len(examples) < 30:
                    examples.append({
                        "split": split,
                        "record": index,
                        "matches": len(matches),
                        "text": text[:800]
                    })

print("TOC CANDIDATE AUDIT")
print("=" * 60)
print("Train candidates:", counts["train"])
print("Validation candidates:", counts["valid"])
print("Total candidates:", sum(counts.values()))

print("\nSAMPLE RECORDS")
print("=" * 60)

for item in examples:
    print(
        f"\n{item['split']} | Record {item['record']} "
        f"| Matches: {item['matches']}"
    )
    print(item["text"])
    print("-" * 60)
