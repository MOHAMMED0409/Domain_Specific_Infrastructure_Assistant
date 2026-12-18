#!/usr/bin/env python3
"""Final integrity and manual-review sampling audit for CPT dataset v3.2.8."""

from pathlib import Path
from collections import Counter
import hashlib
import json
import random
import sys

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"
TRAIN_FILE = DATA_DIR / "train.jsonl"
VALID_FILE = DATA_DIR / "valid.jsonl"
MANIFEST_FILE = DATA_DIR / "source_manifest.jsonl"

SAMPLE_FILE = DATA_DIR / "manual_review_samples_v1.txt"
REPORT_FILE = DATA_DIR / "final_integrity_audit_v1.json"

SEED = 20261217
TRAIN_SAMPLE_SIZE = 20
VALID_SAMPLE_SIZE = 10


def load_jsonl(path):
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Invalid JSON in {path.name}, line {line_number}: {exc}"
                ) from exc
    return rows


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def main():
    for path in (TRAIN_FILE, VALID_FILE, MANIFEST_FILE):
        if not path.is_file():
            raise FileNotFoundError(path)

    print("Loading dataset and manifest...")
    train = load_jsonl(TRAIN_FILE)
    valid = load_jsonl(VALID_FILE)
    manifest = load_jsonl(MANIFEST_FILE)

    manifest_by_split = {
        "train": [],
        "valid": [],
    }
    for row in manifest:
        split = row.get("split")
        if split not in manifest_by_split:
            raise RuntimeError(f"Unexpected manifest split: {split!r}")
        manifest_by_split[split].append(row)

    checks = {}
    details = {}

    checks["train_count_matches_manifest"] = (
        len(train) == len(manifest_by_split["train"])
    )
    checks["valid_count_matches_manifest"] = (
        len(valid) == len(manifest_by_split["valid"])
    )
    checks["manifest_total_matches_dataset"] = (
        len(manifest) == len(train) + len(valid)
    )

    hash_mismatches = []
    missing_text = []
    metadata_mismatches = []

    for split, records in (("train", train), ("valid", valid)):
        rows = manifest_by_split[split]

        for index, record in enumerate(records, 1):
            if not isinstance(record, dict) or not isinstance(record.get("text"), str):
                missing_text.append({"split": split, "record_index": index})
                continue

            if index > len(rows):
                continue

            meta = rows[index - 1]
            if meta.get("record_index") != index:
                metadata_mismatches.append({
                    "split": split,
                    "record_index": index,
                    "manifest_record_index": meta.get("record_index"),
                })

            actual_hash = sha256_text(record["text"])
            if actual_hash != meta.get("text_sha256"):
                hash_mismatches.append({
                    "split": split,
                    "record_index": index,
                    "source": meta.get("source"),
                    "page": meta.get("page"),
                    "expected_sha256": meta.get("text_sha256"),
                    "actual_sha256": actual_hash,
                })

    checks["all_record_hashes_match_manifest"] = not hash_mismatches
    checks["all_records_have_text"] = not missing_text
    checks["manifest_record_indices_match"] = not metadata_mismatches

    source_distribution = {
        split: dict(sorted(Counter(row.get("source", "UNKNOWN")
                                   for row in rows).items()))
        for split, rows in manifest_by_split.items()
    }

    # Deterministic sampling makes the review set reproducible.
    rng = random.Random(SEED)
    train_indices = sorted(rng.sample(
        range(len(train)), min(TRAIN_SAMPLE_SIZE, len(train))
    ))
    valid_indices = sorted(rng.sample(
        range(len(valid)), min(VALID_SAMPLE_SIZE, len(valid))
    ))

    with SAMPLE_FILE.open("w", encoding="utf-8") as out:
        out.write("ASSIGNMENT 1A — CPT DATASET MANUAL REVIEW SAMPLES\n")
        out.write(f"Dataset: {DATA_DIR.name}\n")
        out.write(f"Random seed: {SEED}\n")
        out.write("Review each sample for factual accuracy, coherence, ")
        out.write("technical usefulness, credential leakage, and extraction noise.\n")

        for split, records, indices in (
            ("TRAIN", train, train_indices),
            ("VALIDATION", valid, valid_indices),
        ):
            manifest_split = "train" if split == "TRAIN" else "valid"
            rows = manifest_by_split[manifest_split]

            out.write("\n" + "=" * 90 + "\n")
            out.write(f"{split} SAMPLES ({len(indices)})\n")
            out.write("=" * 90 + "\n")

            for zero_index in indices:
                record_index = zero_index + 1
                record = records[zero_index]
                meta = rows[zero_index]

                out.write("\n" + "-" * 90 + "\n")
                out.write(
                    f"{split} RECORD {record_index} | "
                    f"SOURCE: {meta.get('source')} | "
                    f"PAGE: {meta.get('page')} | "
                    f"TOKENS: {meta.get('token_count')}\n"
                )
                out.write("-" * 90 + "\n")
                out.write(record["text"].rstrip() + "\n")

    checks["sample_file_created"] = SAMPLE_FILE.is_file()

    report = {
        "dataset_version": "v3.2.8",
        "seed": SEED,
        "counts": {
            "train": len(train),
            "valid": len(valid),
            "manifest": len(manifest),
        },
        "source_distribution": source_distribution,
        "checks": checks,
        "hash_mismatch_count": len(hash_mismatches),
        "missing_text_count": len(missing_text),
        "metadata_index_mismatch_count": len(metadata_mismatches),
        "hash_mismatches": hash_mismatches,
        "missing_text_records": missing_text,
        "metadata_index_mismatches": metadata_mismatches,
        "manual_review_sample": {
            "train_records": [i + 1 for i in train_indices],
            "validation_records": [i + 1 for i in valid_indices],
            "sample_file": str(SAMPLE_FILE),
        },
        "automated_integrity_passed": all(checks.values()),
        "manual_review_completed": False,
    }

    REPORT_FILE.write_text(
        json.dumps(report, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print("\n========== FINAL INTEGRITY AUDIT ==========")
    print(f"TRAIN: {len(train):,}")
    print(f"VALID: {len(valid):,}")
    print(f"MANIFEST: {len(manifest):,}")

    for name, passed in checks.items():
        print(f"{name}: {'PASS' if passed else 'FAIL'}")

    print("\nSource distribution:")
    for split, distribution in source_distribution.items():
        print(f"  {split}:")
        for source, count in distribution.items():
            print(f"    {source}: {count}")

    print(f"\nHash mismatches: {len(hash_mismatches)}")
    print(f"Missing/invalid text records: {len(missing_text)}")
    print(f"Manifest index mismatches: {len(metadata_mismatches)}")
    print(f"\nManual review samples: {SAMPLE_FILE}")
    print(f"Audit report: {REPORT_FILE}")

    if not all(checks.values()):
        print("\nRESULT: FAIL — investigate before CPT training.")
        sys.exit(2)

    print("\nRESULT: AUTOMATED INTEGRITY PASS — MANUAL REVIEW STILL REQUIRED.")


if __name__ == "__main__":
    main()
