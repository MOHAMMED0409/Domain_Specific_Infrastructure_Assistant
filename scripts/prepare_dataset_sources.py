import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "02_Preprocessed_Data" / "extracted_text"
OUTPUT_DIR = BASE_DIR / "03_Instruction_Dataset"

OUTPUT_FILE = OUTPUT_DIR / "source_material.txt"

# Relevant technical areas for our assistant
KEYWORDS = [
    "security group",
    "network access",
    "instance",
    "ebs volume",
    "cloudwatch",
    "monitoring",
    "backup",
    "recovery",
    "database",
    "replication",
    "availability",
    "storage class",
    "bucket policy",
    "access control",
    "encryption",
    "troubleshooting",
    "connectivity",
    "performance",
    "configuration",
    "snapshot",
]

MAX_PAGES_PER_DOCUMENT = 100
MIN_PAGE_WORDS = 100


def prepare_sources():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    files = sorted(INPUT_DIR.rglob("*.txt"))

    if not files:
        raise FileNotFoundError("No extracted text files found.")

    total_pages = 0

    with OUTPUT_FILE.open("w", encoding="utf-8") as output:

        for file_path in files:

            print(f"\nScanning: {file_path.name}")

            content = file_path.read_text(
                encoding="utf-8",
                errors="replace"
            )

            pages = re.split(
                r"===== PAGE (\d+) =====",
                content
            )

            candidates = []

            for i in range(1, len(pages), 2):

                page_number = pages[i]
                text = pages[i + 1].strip()

                words = text.split()

                if len(words) < MIN_PAGE_WORDS:
                    continue

                lower_text = text.lower()

                score = sum(
                    1 for keyword in KEYWORDS
                    if keyword in lower_text
                )

                if score > 0:
                    candidates.append({
                        "page": page_number,
                        "text": text,
                        "score": score,
                    })

            # Prioritize pages with more relevant terms.
            candidates.sort(
                key=lambda item: item["score"],
                reverse=True
            )

            selected = candidates[:MAX_PAGES_PER_DOCUMENT]

            output.write(
                f"\n\n{'=' * 70}\n"
                f"SOURCE DOCUMENT: {file_path.name}\n"
                f"{'=' * 70}\n"
            )

            for item in selected:

                output.write(
                    f"\nSOURCE PAGE: {item['page']}\n"
                )
                output.write(item["text"] + "\n")

            total_pages += len(selected)

            print(f"Relevant pages selected: {len(selected)}")

    print("\n========== SOURCE PREPARATION ==========")
    print(f"Total selected pages: {total_pages}")
    print(f"Output file: {OUTPUT_FILE}")


if __name__ == "__main__":
    prepare_sources()