import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"

OUTPUT = DATA / "toc_candidates_verified_review.txt"

TOC_PATTERN = re.compile(
    r"\.{8,}\s*\d{1,5}"
)

total = 0

with OUTPUT.open("w", encoding="utf-8") as out:

    for split in ("train", "valid"):

        path = DATA / f"{split}.jsonl"

        with path.open(encoding="utf-8") as f:

            for index, line in enumerate(f, 1):

                record = json.loads(line)
                text = record["text"]

                matches = TOC_PATTERN.findall(text)

                if len(matches) >= 5:

                    total += 1

                    out.write(
                        f"\nSPLIT: {split}\n"
                        f"RECORD: {index}\n"
                        f"TOC MATCHES: {len(matches)}\n"
                    )

                    out.write("-" * 80 + "\n")
                    out.write(text)
                    out.write("\n" + "=" * 80 + "\n")

print("TOC candidate verification completed.")
print("Total candidates:", total)
print("Output:", OUTPUT)
