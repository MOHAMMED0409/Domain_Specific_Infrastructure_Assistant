import json
import re
import sys
import time
from pathlib import Path
from collections import Counter

# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

ROOT = Path(__file__).resolve().parent.parent

DATA = (
    ROOT
    / "04_Continual_Pretraining"
    / "mlx_data_7b_v3_2_8"
)

MANIFEST = DATA / "source_manifest.jsonl"

OUT = DATA / "quality_review_candidates_v1.jsonl"

PROGRESS_INTERVAL = 2000

# --------------------------------------------------
# PATTERNS
# --------------------------------------------------

patterns = {
    # Long Base64-like strings
    "long_encoded_material": re.compile(
        r"[A-Za-z0-9+/]{300,}={0,2}"
    ),

    # Long contiguous hexadecimal strings
    # Avoids the previous nested-repetition regex
    "long_hex_material": re.compile(
        r"(?<![0-9a-fA-F])[0-9a-fA-F]{200,}(?![0-9a-fA-F])"
    ),

    # Installer and interactive UI content
    "ui_installation_content": re.compile(
        r"(?i)passphrase:|confirm passphrase:|"
        r"storage configuration|confirm destructive action|"
        r"select job resource|press enter to"
    ),

    # Table-heavy content indicators
    "table_like_content": re.compile(
        r"(?i)instance\s*type|default\s*vcpus|"
        r"baseline\s*bandwidth|maximum\s*bandwidth|"
        r"supported db engines"
    ),

    # Potentially concatenated words
    "possible_word_concatenation": re.compile(
        r"[a-z]{5,}[A-Z][a-z]{3,}"
    ),

    # Backup walkthroughs
    "backup_walkthrough": re.compile(
        r"(?i)bacula|backup job|restore files"
    ),
}

# --------------------------------------------------
# LOAD AND VALIDATE MANIFEST
# --------------------------------------------------

def load_manifest():

    if not MANIFEST.exists():
        raise FileNotFoundError(
            f"Manifest not found: {MANIFEST}"
        )

    manifest_by_split = {
        "train": [],
        "valid": []
    }

    print("Loading source manifest...", flush=True)

    with MANIFEST.open(
        "r",
        encoding="utf-8"
    ) as file:

        for line_number, line in enumerate(file, 1):

            if not line.strip():
                continue

            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid manifest JSON at line {line_number}: {exc}"
                )

            split = row.get("split")

            if split not in manifest_by_split:
                raise ValueError(
                    f"Unexpected manifest split: {split}"
                )

            manifest_by_split[split].append(row)

    print(
        "Manifest loaded:",
        f"TRAIN={len(manifest_by_split['train']):,}",
        f"VALID={len(manifest_by_split['valid']):,}",
        flush=True
    )

    return manifest_by_split


# --------------------------------------------------
# SCAN DATASET
# --------------------------------------------------

def scan_split(split, manifest_rows, output):

    path = DATA / f"{split}.jsonl"

    if not path.exists():
        raise FileNotFoundError(
            f"Dataset file not found: {path}"
        )

    print(
        f"\nStarting {split.upper()} audit...",
        flush=True
    )

    scanned = 0
    flagged = 0
    counts = Counter()

    start_time = time.time()

    with path.open(
        "r",
        encoding="utf-8"
    ) as file:

        for index, line in enumerate(file, 1):

            if not line.strip():
                raise ValueError(
                    f"Empty record in {split} at line {index}"
                )

            try:
                record = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Invalid JSON in {split}, line {index}: {exc}"
                )

            text = record.get("text", "")

            if not isinstance(text, str) or not text.strip():
                raise ValueError(
                    f"Missing or invalid text in {split}, record {index}"
                )

            if index > len(manifest_rows):
                raise ValueError(
                    f"Dataset has more records than manifest: {split}"
                )

            flags = []

            for name, pattern in patterns.items():

                if pattern.search(text):
                    flags.append(name)

            if flags:

                meta = manifest_rows[index - 1]

                result = {
                    "split": split,
                    "record_index": index,
                    "source": meta.get("source"),
                    "page": meta.get("page"),
                    "token_count": meta.get("token_count"),
                    "flags": flags,
                    "text": text
                }

                output.write(
                    json.dumps(
                        result,
                        ensure_ascii=False
                    ) + "\n"
                )

                flagged += 1
                counts.update(flags)

            scanned += 1

            if scanned % PROGRESS_INTERVAL == 0:

                elapsed = time.time() - start_time

                print(
                    f"{split.upper()}: "
                    f"{scanned:,} scanned | "
                    f"{flagged:,} flagged | "
                    f"{elapsed:.1f}s elapsed",
                    flush=True
                )

    if scanned != len(manifest_rows):
        raise ValueError(
            f"Record count mismatch for {split}: "
            f"dataset={scanned}, manifest={len(manifest_rows)}"
        )

    elapsed = time.time() - start_time

    print(
        f"{split.upper()} completed: "
        f"{scanned:,} scanned | "
        f"{flagged:,} flagged | "
        f"{elapsed:.1f}s",
        flush=True
    )

    return scanned, flagged, counts


# --------------------------------------------------
# MAIN
# --------------------------------------------------

def main():

    print("=" * 60)
    print("CPT DATASET QUALITY AUDIT - v3.2.9")
    print("=" * 60)

    if not DATA.exists():
        raise FileNotFoundError(
            f"Dataset directory not found: {DATA}"
        )

    manifest = load_manifest()

    total_scanned = 0
    total_flagged = 0
    total_counts = Counter()

    print("\nWriting audit candidates to:", OUT, flush=True)

    # Write a fresh report. Original train/valid files are untouched.
    with OUT.open(
        "w",
        encoding="utf-8"
    ) as output:

        for split in ("train", "valid"):

            scanned, flagged, counts = scan_split(
                split,
                manifest[split],
                output
            )

            total_scanned += scanned
            total_flagged += flagged
            total_counts.update(counts)

    print("\n" + "=" * 60)
    print("QUALITY AUDIT COMPLETED")
    print("=" * 60)

    print(f"Total records scanned : {total_scanned:,}")
    print(f"Total flagged records: {total_flagged:,}")

    print("\nFlag counts:")

    for name, count in total_counts.most_common():
        print(f"{name}: {count:,}")

    print("\nOutput file:")
    print(OUT)

    print("\nOriginal dataset files were not modified.")


if __name__ == "__main__":

    try:
        main()

    except KeyboardInterrupt:
        print(
            "\nAudit interrupted by user. "
            "The partial report may be incomplete.",
            file=sys.stderr
        )
        sys.exit(130)

    except Exception as exc:
        print(
            f"\nAUDIT FAILED: {exc}",
            file=sys.stderr
        )
        sys.exit(1)
