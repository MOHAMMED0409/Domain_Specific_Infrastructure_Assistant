import json
import re
import time
import hashlib
import os
from pathlib import Path
from collections import Counter

import requests

try:
    from dotenv import load_dotenv
except ImportError:
    def load_dotenv(dotenv_path=None):
        """Minimal .env loader fallback when python-dotenv is not installed."""
        env_path = Path(dotenv_path) if dotenv_path else Path(__file__).resolve().parent.parent / ".env"
        if not env_path.is_file():
            return False
        for raw_line in env_path.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip("\"'"))
        return True

load_dotenv()

# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_FILE = (
    BASE_DIR
    / "03_Instruction_Dataset"
    / "source_material.txt"
)

OUTPUT_FILE = (
    BASE_DIR
    / "03_Instruction_Dataset"
    / "instruction_dataset.jsonl"
)

OLLAMA_URL = "http://localhost:11434/api/chat"
MODEL = os.getenv("LLM_MODEL")

TOTAL_PAIRS = 50
MIN_WORDS = 30
TARGET_MIN_WORDS = 40
TARGET_MAX_WORDS = 55

MAX_RETRIES = 4
REQUEST_TIMEOUT = 600

# Exact required distribution
TARGET_DISTRIBUTION = {
    "factual": 20,
    "procedural": 15,
    "comparative": 15,
}


# ============================================================
# SOURCE LOADING
# ============================================================

def load_source_pages():

    if not SOURCE_FILE.exists():
        raise FileNotFoundError(
            f"Source file not found: {SOURCE_FILE}"
        )

    text = SOURCE_FILE.read_text(encoding="utf-8")

    documents = re.split(
        r"SOURCE DOCUMENT:\s*",
        text
    )

    pages = []

    for document in documents[1:]:

        lines = document.splitlines()

        if not lines:
            continue

        document_name = lines[0].strip()

        sections = re.split(
            r"SOURCE PAGE:\s*(\d+)\s*",
            document
        )

        for index in range(1, len(sections), 2):

            page_number = sections[index]
            content = sections[index + 1].strip()

            words = content.split()

            if len(words) < 100:
                continue

            pages.append({
                "document": document_name,
                "page": page_number,
                "text": content
            })

    if not pages:
        raise ValueError(
            "No usable source pages found. "
            "Check source_material.txt."
        )

    return pages


# ============================================================
# DATASET RESUME SUPPORT
# ============================================================

def load_existing_dataset():

    existing_records = []
    seen_questions = set()

    if not OUTPUT_FILE.exists():
        return existing_records, seen_questions

    with OUTPUT_FILE.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                record = json.loads(line)

                question = normalize_question(
                    record["instruction"]
                )

                if question in seen_questions:
                    continue

                existing_records.append(record)
                seen_questions.add(question)

            except (json.JSONDecodeError, KeyError) as error:

                print(
                    f"Skipping invalid existing record "
                    f"at line {line_number}: {error}"
                )

    return existing_records, seen_questions


def normalize_question(question):

    return re.sub(
        r"\W+",
        " ",
        question.lower()
    ).strip()


# ============================================================
# CATEGORY MANAGEMENT
# ============================================================

def get_next_category(records):

    counts = Counter(
        record.get("category")
        for record in records
    )

    remaining = {
        category: target - counts[category]
        for category, target in TARGET_DISTRIBUTION.items()
    }

    available = [
        category
        for category, count in remaining.items()
        if count > 0
    ]

    if not available:
        return None

    # Generate from the category with the most remaining records.
    return max(
        available,
        key=lambda category: remaining[category]
    )


# ============================================================
# OLLAMA REQUEST
# ============================================================

def build_prompt(category, source):

    category_instructions = {

        "factual": """
Create a factual question testing understanding of
a technical concept, component, feature, purpose,
configuration or operational behaviour.
""",

        "procedural": """
Create a procedural question asking how to perform
a documented configuration, investigation or
troubleshooting task.

Only include steps supported by the source.
Do not invent commands or configuration values.
""",

        "comparative": """
Create a comparative question examining differences,
advantages, limitations or use cases of two or more
concepts supported by the supplied source.

If the source does not support a meaningful comparison,
return an error instead of inventing information.
"""
    }

    return f"""
You are creating training data for an Enterprise
IT Infrastructure Troubleshooting Assistant.

SOURCE DOCUMENT:
{source['document']}

SOURCE PAGE:
{source['page']}

SOURCE CONTENT:
{source['text'][:7000]}

TASK:
Generate EXACTLY ONE instruction-response pair.

QUESTION CATEGORY:
{category}

CATEGORY REQUIREMENTS:
{category_instructions[category]}

STRICT RESPONSE REQUIREMENTS:

1. The answer MUST contain at least 30 words.
2. Target 45 to 60 words per answer.
3. Use 2 or 3 complete sentences.
4. Write 1 to 3 concise sentences.
5. Each response must be written in your own words.
6. Do not copy text verbatim.
7. Explain the technical concept accurately.
8. Include relevant operational context where supported.
9. Never invent technical facts.
10. Do not introduce unsupported commands, limits,
   configurations or numerical values.
11. Avoid generic questions.
12. Avoid repetitive question phrasing.
13. Answer only using the supplied source.
14. If the source is insufficient, return an error.

IMPORTANT:
Count the words in your answer before returning it.
Do not return an answer shorter than 30 words.

Return valid JSON only, using this structure:

{{
    "instruction": "A specific technical question",
    "input": "",
    "output": "A technically accurate answer of 40 to 55 words.",
    "category": "{category}"
}}

Do not include Markdown fences or additional commentary.
"""


def call_ollama(prompt):

    response = requests.post(
        OLLAMA_URL,
        json={
            "model": MODEL,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "You are a precise technical dataset "
                        "generation assistant. Follow the "
                        "requested JSON schema exactly. "
                        "Use only supplied source information."
                    )
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "format": "json",
            "stream": False,
            "options": {
                "temperature": 0.2,
                "num_predict": 1500,
                "num_ctx": 8192
            }
        },
        timeout=REQUEST_TIMEOUT
    )

    response.raise_for_status()

    result = response.json()

    if "message" not in result:
        raise ValueError("Ollama returned no message.")

    content = result["message"].get("content", "")

    if not content:
        raise ValueError("Ollama returned empty content.")

    return json.loads(content)


# ============================================================
# VALIDATION
# ============================================================

def validate_pair(pair, category, seen_questions):

    if not isinstance(pair, dict):
        raise ValueError("Response is not a JSON object.")

    required_fields = {
        "instruction",
        "input",
        "output",
        "category"
    }

    if not required_fields.issubset(pair):
        raise ValueError("Required JSON fields are missing.")

    instruction = pair["instruction"]
    answer = pair["output"]

    if not isinstance(instruction, str):
        raise ValueError("Instruction must be text.")

    if not isinstance(answer, str):
        raise ValueError("Output must be text.")

    instruction = instruction.strip()
    answer = answer.strip()

    if len(instruction.split()) < 5:
        raise ValueError("Question is too short.")

    answer_words = len(answer.split())

    if answer_words < MIN_WORDS:
        raise ValueError(
            f"Answer contains {answer_words} words. "
            f"Minimum required: {MIN_WORDS}."
        )

    if pair["category"] != category:
        raise ValueError(
            f"Expected category {category}, "
            f"received {pair['category']}."
        )

    normalized = normalize_question(instruction)

    if normalized in seen_questions:
        raise ValueError("Duplicate question detected.")

    return instruction, answer, normalized


# ============================================================
# GENERATE ONE PAIR
# ============================================================


def generate_one_pair(
    category,
    source,
    seen_questions,
    pair_number
):

    base_prompt = build_prompt(category, source)

    correction = ""

    for attempt in range(1, MAX_RETRIES + 1):

        print(
            f"Pair {pair_number}/50 | "
            f"{category.upper()} | "
            f"Attempt {attempt}/{MAX_RETRIES}"
        )

        try:

            prompt = base_prompt + correction

            pair = call_ollama(prompt)

            instruction, answer, normalized = validate_pair(
                pair,
                category,
                seen_questions
            )

            record = {
                "instruction": instruction,
                "input": pair.get("input", ""),
                "output": answer,
                "category": category,
                "source_document": source["document"],
                "source_page": source["page"]
            }

            print(
                f"Accepted: {len(answer.split())} words"
            )

            return record, normalized

        except Exception as error:

            print(f"Generation failed: {error}")

            # If the response is too short, ask Ollama
            # to expand it using the same source passage.

            if "Answer contains" in str(error):

                correction = f"""

IMPORTANT CORRECTION TO YOUR PREVIOUS RESPONSE:

Your previous answer did not meet the minimum
word-count requirement.

Generate a NEW answer for the same question.

Requirements:
- Minimum 30 words.
- Target 45 to 60 words.
- Use 2 or 3 complete sentences.
- Explain the technical concept and its purpose.
- Include operational context supported by the source.
- Do not add unsupported technical information.
- Do not repeat the same short answer.

The previous attempt was rejected.
You MUST provide a sufficiently detailed answer.
"""

            else:

                correction = """

IMPORTANT:
Your previous response was invalid.
Carefully follow the requested JSON schema.
Generate a fresh, valid response.
"""

            if attempt < MAX_RETRIES:
                print("Retrying with corrective instructions...\n")
                time.sleep(2)

    raise RuntimeError(
        f"Unable to generate valid pair {pair_number} "
        f"after {MAX_RETRIES} attempts."
    )

# ============================================================
# SAVE PROGRESS
# ============================================================

def save_record(record):

    with OUTPUT_FILE.open(
        "a",
        encoding="utf-8"
    ) as file:

        file.write(
            json.dumps(
                record,
                ensure_ascii=False
            ) + "\n"
        )


# ============================================================
# MAIN
# ============================================================

def main():

    if not MODEL:
        raise ValueError(
            "LLM_MODEL is not set. Copy .env.example to .env and set LLM_MODEL (e.g. qwen2.5:7b)."
        )

    print("=" * 60)
    print("DOMAIN-SPECIFIC DATASET GENERATION")
    print("=" * 60)

    print("\nLoading source passages...")

    pages = load_source_pages()

    print(f"Available source pages: {len(pages)}")

    records, seen_questions = load_existing_dataset()

    print(f"Existing valid records: {len(records)}")

    counts = Counter(
        record.get("category")
        for record in records
    )

    print("Existing category distribution:", dict(counts))

    if len(records) >= TOTAL_PAIRS:
        print("\nDataset already contains 50 records.")
        return

    # Deterministic source selection for reproducibility.
    source_index = len(records)

    while len(records) < TOTAL_PAIRS:

        category = get_next_category(records)

        if category is None:
            break

        source = pages[source_index % len(pages)]

        source_index += 1

        pair_number = len(records) + 1

        print("\n" + "-" * 60)
        print(
            f"Generating pair {pair_number}/{TOTAL_PAIRS}"
        )
        print(f"Category: {category}")
        print(f"Source: {source['document']}")
        print(f"Source page: {source['page']}")

        try:

            record, normalized = generate_one_pair(
                category,
                source,
                seen_questions,
                pair_number
            )

            save_record(record)

            records.append(record)
            seen_questions.add(normalized)

            counts = Counter(
                item["category"]
                for item in records
            )

            print("\nSaved successfully.")
            print(f"Progress: {len(records)}/50")
            print("Categories:", dict(counts))

        except Exception as error:

            print(f"\nStopped safely: {error}")
            print(
                "Previously saved records are preserved."
            )
            print(
                "Correct the issue and run the script again."
            )
            return

    print("\n" + "=" * 60)
    print("DATASET GENERATION SUMMARY")
    print("=" * 60)

    counts = Counter(
        record["category"]
        for record in records
    )

    print(f"Total records: {len(records)}")

    for category, target in TARGET_DISTRIBUTION.items():

        print(
            f"{category}: "
            f"{counts[category]}/{target}"
        )

    print(f"\nOutput: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()