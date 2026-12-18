import re
from pathlib import Path
from collections import Counter

BASE_DIR = Path(__file__).resolve().parent.parent

FILES = [
    BASE_DIR / "02_Preprocessed_Data" / "cleaned_corpus_v2.txt",
    BASE_DIR / "04_Continual_Pretraining" / "mlx_data_7b_v2" / "train.jsonl",
    BASE_DIR / "04_Continual_Pretraining" / "mlx_data_7b_v2" / "valid.jsonl",
]

CJK_PATTERN = re.compile(r"[\u4e00-\u9fff]")
CYRILLIC_PATTERN = re.compile(r"[\u0400-\u04FF]")
ARABIC_PATTERN = re.compile(r"[\u0600-\u06FF]")
DEVANAGARI_PATTERN = re.compile(r"[\u0900-\u097F]")

PATTERNS = {
    "Chinese": CJK_PATTERN,
    "Cyrillic": CYRILLIC_PATTERN,
    "Arabic": ARABIC_PATTERN,
    "Devanagari": DEVANAGARI_PATTERN,
}

for file_path in FILES:

    print("\n" + "=" * 70)
    print(f"FILE: {file_path.name}")
    print("=" * 70)

    if not file_path.exists():
        print("File not found")
        continue

    counts = Counter()
    examples = {name: [] for name in PATTERNS}

    with file_path.open(encoding="utf-8") as file:

        for line_number, line in enumerate(file, start=1):

            for language, pattern in PATTERNS.items():

                matches = pattern.findall(line)

                if matches:
                    counts[language] += len(matches)

                    if len(examples[language]) < 3:
                        examples[language].append(
                            (line_number, line[:350].strip())
                        )

    for language in PATTERNS:

        print(f"\n{language} characters: {counts[language]}")

        for line_number, text in examples[language]:
            print(f"  Line {line_number}: {text}")