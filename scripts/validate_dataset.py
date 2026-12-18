import json
import random
import re
from collections import Counter
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATASET_FILE = BASE_DIR / "03_Instruction_Dataset" / "instruction_dataset.jsonl"
REPORT_FILE = BASE_DIR / "06_Model_Evaluation" / "dataset_quality_report.txt"
SAMPLE_FILE = BASE_DIR / "06_Model_Evaluation" / "manual_review_sample.jsonl"

MIN_WORDS = 30
SAMPLE_SIZE = 15
EXPECTED_RECORDS = 50
ALLOWED_CATEGORIES = {"factual", "procedural", "comparative"}


def word_count(text):
    return len(re.findall(r"\b[\w'-]+\b", text))


def sentence_count(text):
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    return len([s for s in sentences if s.strip()])


def normalize(text):
    text = text.lower()
    text = re.sub(r"https?://\S+", "<URL>", text)
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "<NUM>", text)
    text = re.sub(r'["“”\'].*?["“”\']', "<QUOTED>", text)
    text = re.sub(r"[^a-z0-9<> ]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def template_signature(instruction):
    words = normalize(instruction).split()
    return " ".join(words[:4])


def load_dataset():
    records = []

    with DATASET_FILE.open("r", encoding="utf-8") as file:
        for line_number, line in enumerate(file, start=1):
            if not line.strip():
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON on line {line_number}: {exc}"
                )

    return records


def main():
    REPORT_FILE.parent.mkdir(parents=True, exist_ok=True)

    records = load_dataset()
    issues = []

    category_counts = Counter()
    template_counts = Counter()
    normalized_questions = Counter()
    normalized_answers = Counter()

    print("=" * 60)
    print("DATASET QUALITY VALIDATION")
    print("=" * 60)
    print(f"Total records loaded: {len(records)}")

    if len(records) != EXPECTED_RECORDS:
        issues.append(
            f"Expected {EXPECTED_RECORDS} records, found {len(records)}."
        )

    for index, record in enumerate(records, start=1):
        instruction = str(record.get("instruction", "")).strip()
        answer = str(record.get("output", "")).strip()
        additional_input = str(record.get("input", "")).strip()
        category = str(record.get("category", "")).strip().lower()

        if not instruction:
            issues.append(f"Record {index}: missing instruction.")

        if not answer:
            issues.append(f"Record {index}: missing output.")

        if category not in ALLOWED_CATEGORIES:
            issues.append(
                f"Record {index}: invalid category '{category}'."
            )
        else:
            category_counts[category] += 1

        count = word_count(answer)
        if count < MIN_WORDS:
            issues.append(
                f"Record {index}: output has {count} words "
                f"(minimum {MIN_WORDS})."
            )

        sentences = sentence_count(answer)
        if sentences < 1 or sentences > 3:
            issues.append(
                f"Record {index}: output has approximately "
                f"{sentences} sentences (expected 1–3)."
            )

        if instruction:
            normalized_questions[normalize(instruction)] += 1
            template_counts[template_signature(instruction)] += 1

        if answer:
            normalized_answers[normalize(answer)] += 1

        if not record.get("source_document"):
            issues.append(f"Record {index}: missing source_document.")

        if not record.get("source_page"):
            issues.append(f"Record {index}: missing source_page.")

    for question, count in normalized_questions.items():
        if question and count > 1:
            issues.append(
                f"Duplicate instruction ({count} occurrences): {question}"
            )

    for answer, count in normalized_answers.items():
        if answer and count > 1:
            issues.append(
                f"Duplicate output ({count} occurrences)."
            )

    template_limit = max(1, int(len(records) * 0.20))
    frequent_templates = {
        template: count
        for template, count in template_counts.items()
        if template and count > template_limit
    }

    for template, count in frequent_templates.items():
        issues.append(
            f"Instruction opening '{template}' appears {count} times "
            f"(maximum allowed: {template_limit})."
        )

    random.seed(42)
    sample = random.sample(records, min(SAMPLE_SIZE, len(records)))

    with SAMPLE_FILE.open("w", encoding="utf-8") as file:
        for record in sample:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")

    report = [
        "DATASET QUALITY VALIDATION REPORT",
        "=" * 60,
        f"Total records: {len(records)}",
        "",
        "CATEGORY DISTRIBUTION",
    ]

    for category in sorted(ALLOWED_CATEGORIES):
        report.append(
            f"{category}: {category_counts.get(category, 0)}"
        )

    report.extend([
        "",
        "QUALITY CHECKS",
        f"Minimum output length: {MIN_WORDS} words",
        "Output sentence count: 1–3",
        "Duplicate instructions: checked",
        "Duplicate outputs: checked",
        "Repeated instruction openings: checked",
        "Source references: checked",
        "",
        "INSTRUCTION OPENING FREQUENCY",
    ])

    for template, count in template_counts.most_common():
        percentage = count / len(records) * 100 if records else 0
        report.append(
            f"{template}: {count} ({percentage:.1f}%)"
        )

    report.extend(["", "ISSUES FOUND"])

    if issues:
        report.extend(f"- {issue}" for issue in issues)
    else:
        report.append("No automated validation issues found.")

    report.extend([
        "",
        f"Manual review sample: {SAMPLE_FILE}",
        "Automated checks do not establish factual correctness. "
        "Compare sampled outputs against their source pages."
    ])

    REPORT_FILE.write_text("\n".join(report), encoding="utf-8")

    print("\nCATEGORY DISTRIBUTION")
    for category in sorted(ALLOWED_CATEGORIES):
        print(f"{category}: {category_counts.get(category, 0)}")

    print(f"\nIssues found: {len(issues)}")
    for issue in issues:
        print(" -", issue)

    print("\nGenerated files:")
    print(f"Quality report: {REPORT_FILE}")
    print(f"Manual review: {SAMPLE_FILE}")
    print("\nValidation completed.")


if __name__ == "__main__":
    main()