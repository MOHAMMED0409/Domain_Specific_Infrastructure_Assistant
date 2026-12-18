#!/usr/bin/env python3
"""
Build CPT dataset v3.2.9 from the immutable v3.2.8 baseline.

Safety design:
- Never modifies v3.2.8.
- Excludes ONLY records explicitly approved in toc_exclusion_approvals.csv.
- Refuses to run if the approval file is missing, malformed, duplicated,
  or contains records that do not exist in the source manifest.
- Preserves train/valid split and record order.
- Rebuilds source_manifest.jsonl and writes exclusion_manifest.jsonl,
  comparison_report.json, and integrity_audit.json.
- Does not tokenize or rewrite record text.
"""

from pathlib import Path
from collections import Counter
import csv
import hashlib
import json
import sys

ROOT = Path(__file__).resolve().parent.parent
BASE = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"
OUT = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_9"

APPROVALS = ROOT / "04_Continual_Pretraining" / "toc_exclusion_approvals.csv"
SPLITS = {
    "train": BASE / "train.jsonl",
    "valid": BASE / "valid.jsonl",
}
SOURCE_MANIFEST = BASE / "source_manifest.jsonl"

def sha(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()

def load_jsonl(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"Blank JSONL line: {path}:{line_no}")
            obj = json.loads(line)
            if set(obj) != {"text"} or not isinstance(obj["text"], str) or not obj["text"].strip():
                raise ValueError(f"Unexpected/invalid JSONL record: {path}:{line_no}")
            rows.append(obj)
    return rows

def load_manifest(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            row = json.loads(line)
            required = {"split", "record_index", "source", "page", "token_count", "text_sha256"}
            if not required.issubset(row):
                raise ValueError(f"Manifest missing fields at line {line_no}")
            rows.append(row)
    return rows

def load_approvals(path):
    if not path.exists():
        raise FileNotFoundError(
            f"Missing {path}. Review the 88 candidates and create this CSV first."
        )
    approved = {}
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        required = {"split", "record_index", "decision", "reason", "reviewer"}
        if not reader.fieldnames or not required.issubset(reader.fieldnames):
            raise ValueError(f"Approval CSV must contain columns: {sorted(required)}")
        for row in reader:
            split = row["split"].strip().lower()
            idx = int(row["record_index"])
            decision = row["decision"].strip().upper()
            reason = row["reason"].strip()
            reviewer = row["reviewer"].strip()
            if split not in SPLITS or idx < 1:
                raise ValueError(f"Invalid split/index: {split}/{idx}")
            if decision not in {"EXCLUDE", "KEEP"}:
                raise ValueError(f"Decision must be EXCLUDE or KEEP: {split}/{idx}")
            if decision == "EXCLUDE" and (not reason or not reviewer):
                raise ValueError(f"EXCLUDE requires reason and reviewer: {split}/{idx}")
            key = (split, idx)
            if key in approved:
                raise ValueError(f"Duplicate approval: {key}")
            approved[key] = {"decision": decision, "reason": reason, "reviewer": reviewer}
    return approved

def write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def main():
    if not BASE.is_dir():
        raise FileNotFoundError(f"Baseline not found: {BASE}")
    if OUT.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {OUT}")
    for p in [*SPLITS.values(), SOURCE_MANIFEST]:
        if not p.is_file():
            raise FileNotFoundError(f"Required baseline file missing: {p}")

    approvals = load_approvals(APPROVALS)
    base = {split: load_jsonl(path) for split, path in SPLITS.items()}
    manifest = load_manifest(SOURCE_MANIFEST)

    manifest_by_key = {}
    for row in manifest:
        key = (row["split"], int(row["record_index"]))
        if key in manifest_by_key:
            raise ValueError(f"Duplicate manifest key: {key}")
        manifest_by_key[key] = row

    # Verify baseline files, manifest counts and hashes before filtering.
    for split, records in base.items():
        for idx, record in enumerate(records, 1):
            key = (split, idx)
            if key not in manifest_by_key:
                raise ValueError(f"Missing manifest entry: {key}")
            if sha(record["text"]) != manifest_by_key[key]["text_sha256"]:
                raise ValueError(f"Baseline hash mismatch: {key}")

    valid_keys = set(manifest_by_key)
    unknown = set(approvals) - valid_keys
    if unknown:
        raise ValueError(f"Approval references unknown records: {sorted(unknown)[:20]}")

    # No silent exclusion: only explicit EXCLUDE approvals are applied.
    exclusions = {
        key: value for key, value in approvals.items()
        if value["decision"] == "EXCLUDE"
    }

    kept = {}
    for split, records in base.items():
        kept[split] = [
            rec for idx, rec in enumerate(records, 1)
            if (split, idx) not in exclusions
        ]

    OUT.mkdir(parents=True, exist_ok=False)
    for split, records in kept.items():
        write_jsonl(OUT / f"{split}.jsonl", records)

    # Rebuild manifest with new contiguous record indices.
    new_manifest = []
    exclusion_rows = []
    for split in ("train", "valid"):
        old_rows = {int(r["record_index"]): r for r in manifest if r["split"] == split}
        new_index = 0
        for old_index, record in enumerate(base[split], 1):
            key = (split, old_index)
            old_meta = old_rows[old_index]
            if key in exclusions:
                decision = exclusions[key]
                exclusion_rows.append({
                    "split": split,
                    "original_record_index": old_index,
                    "source": old_meta["source"],
                    "page": old_meta["page"],
                    "token_count": old_meta["token_count"],
                    "text_sha256": old_meta["text_sha256"],
                    "decision": "EXCLUDE",
                    "reason": decision["reason"],
                    "reviewer": decision["reviewer"],
                })
                continue
            new_index += 1
            new_manifest.append({
                "split": split,
                "record_index": new_index,
                "source": old_meta["source"],
                "page": old_meta["page"],
                "token_count": old_meta["token_count"],
                "text_sha256": sha(record["text"]),
            })

    write_jsonl(OUT / "source_manifest.jsonl", new_manifest)
    write_jsonl(OUT / "exclusion_manifest.jsonl", exclusion_rows)

    # Independent output checks.
    audit = {"passed": True, "checks": {}, "counts": {}}
    for split in ("train", "valid"):
        rows = load_jsonl(OUT / f"{split}.jsonl")
        meta = [r for r in new_manifest if r["split"] == split]
        hash_ok = all(
            sha(rows[i]["text"]) == meta[i]["text_sha256"]
            for i in range(len(rows))
        )
        audit["counts"][split] = len(rows)
        audit["checks"][f"{split}_count_matches_manifest"] = len(rows) == len(meta)
        audit["checks"][f"{split}_hashes_match_manifest"] = hash_ok
    audit["checks"]["manifest_total_matches"] = (
        len(new_manifest) == len(kept["train"]) + len(kept["valid"])
    )
    audit["checks"]["exclusion_count_matches_approvals"] = (
        len(exclusion_rows) == len(exclusions)
    )
    audit["passed"] = all(audit["checks"].values())

    report = {
        "baseline": "mlx_data_7b_v3_2_8",
        "output": "mlx_data_7b_v3_2_9",
        "method": "explicit human-approved exclusions only; no text rewriting",
        "baseline_counts": {k: len(v) for k, v in base.items()},
        "output_counts": {k: len(v) for k, v in kept.items()},
        "approved_decisions": len(approvals),
        "excluded_records": len(exclusion_rows),
        "kept_decisions": sum(v["decision"] == "KEEP" for v in approvals.values()),
        "integrity_audit": audit,
    }
    (OUT / "integrity_audit.json").write_text(
        json.dumps(audit, indent=2), encoding="utf-8"
    )
    (OUT / "comparison_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )

    print(json.dumps(report, indent=2))
    if not audit["passed"]:
        raise SystemExit("Integrity audit FAILED. Do not train on this dataset.")
    print(f"\nCreated: {OUT}")
    print("Status: PASS — integrity only; manual content approval remains separate.")

if __name__ == "__main__":
    main()
