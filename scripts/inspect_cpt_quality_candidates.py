import json
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"

SOURCE = DATA / "quality_review_candidates_v1.jsonl"
OUTPUT = DATA / "quality_review_examples_v1.txt"

examples = defaultdict(list)
counts = defaultdict(int)

with SOURCE.open(encoding="utf-8") as f:
    for line in f:
        row = json.loads(line)

        for flag in row["flags"]:
            counts[flag] += 1

            if len(examples[flag]) < 10:
                examples[flag].append(row)

with OUTPUT.open("w", encoding="utf-8") as out:
    out.write("CPT DATASET QUALITY REVIEW\n")
    out.write("=" * 80 + "\n\n")

    for flag, count in sorted(
        counts.items(),
        key=lambda x: x[1],
        reverse=True
    ):
        out.write(f"\nCATEGORY: {flag}\n")
        out.write(f"TOTAL FLAGS: {count}\n")
        out.write("-" * 80 + "\n")

        for row in examples[flag]:
            out.write(
                f"\nSplit: {row['split']} | "
                f"Record: {row['record_index']} | "
                f"Source: {row['source']} | "
                f"Page: {row['page']}\n"
            )

            out.write(
                row["text"][:1200].replace("\n", " ")
                + "\n"
            )

print("Inspection report created:")
print(OUTPUT)

print("\nCategory counts:")
for flag, count in sorted(
    counts.items(),
    key=lambda x: x[1],
    reverse=True
):
    print(f"{flag}: {count}")
