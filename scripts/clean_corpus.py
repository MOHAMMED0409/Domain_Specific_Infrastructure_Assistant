import re
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

INPUT_DIR = BASE_DIR / "02_Preprocessed_Data" / "extracted_text"
OUTPUT_DIR = BASE_DIR / "02_Preprocessed_Data"

OUTPUT_FILE = OUTPUT_DIR / "cleaned_corpus_v2.txt"
REPORT_FILE = OUTPUT_DIR / "corpus_cleaning_report_v2.txt"


def normalize_text(text):
    """Normalize PDF extraction artifacts without removing technical content."""

    replacements = {
        "\ufb00": "ff",
        "\ufb01": "fi",
        "\ufb02": "fl",
        "\ufb03": "ffi",
        "\ufb04": "ffl",
        "\u00a0": " ",
        "\u200b": "",
        "\u00ad": "",
        "\ufb05": "st",
        "\ufb06": "st",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def remove_repeated_noise(text):
    """Remove common repeated PDF headers and standalone page numbers."""

    cleaned_lines = []

    for line in text.splitlines():
        line = line.strip()

        if not line:
            cleaned_lines.append("")
            continue

        # Copyright notices
        if re.search(r"Copyright\s*©", line, re.IGNORECASE):
            continue

        # Repeated AWS documentation headers
        if re.fullmatch(
            r"(Amazon .{2,100} User Guide|User Guide)",
            line,
            re.IGNORECASE,
        ):
            continue

        # Standalone Roman or Arabic page numbers
        if re.fullmatch(r"(?:[ivxlcdm]+|\d+)", line, re.IGNORECASE):
            continue

        cleaned_lines.append(line)

    text = "\n".join(cleaned_lines)
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def is_table_of_contents(text):
    """Identify pages dominated by table-of-contents entries."""

    lines = [line.strip() for line in text.splitlines() if line.strip()]

    has_toc_heading = any(
        re.search(r"\bTable of Contents\b", line, re.IGNORECASE)
        for line in lines
    )

    if not has_toc_heading or len(lines) < 5:
        return False

    dot_leader_lines = sum(
        bool(re.search(r"\.{3,}", line))
        for line in lines
    )

    return dot_leader_lines >= 4


def process_corpus():

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    source_files = sorted(INPUT_DIR.rglob("*.txt"))

    if not source_files:
        raise FileNotFoundError(
            f"No extracted text files found in {INPUT_DIR}"
        )

    total_pages = 0
    skipped_pages = 0
    total_words = 0
    total_chars = 0

    report = []

    with OUTPUT_FILE.open("w", encoding="utf-8") as corpus:

        for file_path in source_files:

            print(f"Cleaning: {file_path.name}")

            raw_text = file_path.read_text(
                encoding="utf-8",
                errors="replace",
            )

            pages = re.split(
                r"===== PAGE (\d+) =====",
                raw_text,
            )

            corpus.write(
                f"\n\n===== SOURCE: {file_path.name} =====\n"
            )

            file_pages = 0
            file_skipped = 0
            file_words = 0

            for index in range(1, len(pages), 2):

                page_number = pages[index]
                page_content = pages[index + 1]

                cleaned = normalize_text(page_content)
                cleaned = remove_repeated_noise(cleaned)

                if len(cleaned) < 100:
                    file_skipped += 1
                    continue

                if is_table_of_contents(cleaned):
                    file_skipped += 1
                    continue

                words = len(cleaned.split())

                corpus.write(
                    f"\n--- PAGE {page_number} ---\n"
                )
                corpus.write(cleaned + "\n")

                file_pages += 1
                file_words += words

            total_pages += file_pages
            skipped_pages += file_skipped
            total_words += file_words

            file_chars = sum(
                len(line)
                for line in []
            )

            report.append(
                f"{file_path.name}: "
                f"{file_pages} retained pages, "
                f"{file_skipped} skipped pages, "
                f"{file_words} words"
            )

    total_chars = OUTPUT_FILE.stat().st_size

    summary = [
        "CORPUS CLEANING REPORT",
        "=" * 60,
        *report,
        "=" * 60,
        f"Total retained pages: {total_pages}",
        f"Total skipped pages: {skipped_pages}",
        f"Total words: {total_words}",
        f"Output characters/bytes: {total_chars}",
        f"Output file: {OUTPUT_FILE}",
    ]

    REPORT_FILE.write_text(
        "\n".join(summary),
        encoding="utf-8",
    )

    print("\n".join(summary))


if __name__ == "__main__":
    process_corpus()