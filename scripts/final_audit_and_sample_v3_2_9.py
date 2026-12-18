#!/usr/bin/env python3
"""
Final read-only audit and reproducible manual-review sampler for CPT v3.2.9.
- Does not modify train.jsonl, valid.jsonl, or source_manifest.jsonl.
- Recognizes bracketed redaction placeholders as complete values.
- Reports security patterns and exact duplicates for review.
- Creates a deterministic, source-stratified 50-record manual-review sample.
"""
from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import random
import re
import sys

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_9"
TRAIN = DATA / "train.jsonl"
VALID = DATA / "valid.jsonl"
MANIFEST = DATA / "source_manifest.jsonl"

SEED = 20261217
TRAIN_SAMPLE_SIZE = 40
VALID_SAMPLE_SIZE = 10

AWS_KEY = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}")
PEM = re.compile(
    r"-{5}\s*(?:BEGIN|END)\s+(?:(?:RSA|EC|DSA|ENCRYPTED|OPENSSH)\s+)?PRIVATE\s+KEY\s*-{5}",
    re.I,
)
URL_CRED = re.compile(r"(?i)(https?://[^/\s:@]+:)([^@\s/]+)@")
# Bracketed values are captured as a whole (including spaces), avoiding the
# earlier false positive where "[VALUE MASKED]" was parsed as "[VALUE".
SECRET_ASSIGNMENT = re.compile(
    r"""(?ix)
    \b(?:aws_secret_access_key|secret_access_key|client_secret|api_secret|
       api_key|access_token|refresh_token|password|passwd|pwd)\b
    \s*[:=]\s*
    (?P<value>
        \[[^\]\r\n]*\] |
        <[^>\r\n]*> |
        "(?:[^"\\]|\\.)*" |
        '(?:[^'\\]|\\.)*' |
        \$[A-Za-z_][A-Za-z0-9_]* |
        [^\s"'`,;}\]]+
    )
    """
)
SAFE_VALUES = {
    "", "redacted", "redacted_secret", "value_masked",
    "[redacted]", "[redacted_secret]", "[value_masked]",
    "[value masked]", "[redacted_url_credential]", "[redacted_token]",
    "[redacted_aws_access_key_id]", "[redacted_temporary_password]",
    "<redacted>", "<redacted_secret>", "<sys_password>",
    "password", "mypassword", "your_password", "example", "changeme",
    "xxxxx", "xxxx", "$secret_name", "$password", "$db_password",
}

def load_jsonl(path):
    records = []
    with path.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"{path.name}: blank line {line_no}")
            obj = json.loads(line)
            if not isinstance(obj, dict) or not isinstance(obj.get("text"), str) or not obj["text"].strip():
                raise ValueError(f"{path.name}: invalid text at line {line_no}")
            records.append(obj)
    return records

def load_manifest():
    rows = []
    with MANIFEST.open(encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"Manifest blank line {line_no}")
            rows.append(json.loads(line))
    return rows

def security_scan(text):
    findings = Counter()
    for name, regex in (
        ("aws_access_key_id", AWS_KEY),
        ("bearer_token", BEARER),
        ("private_key_marker", PEM),
    ):
        n = len(regex.findall(text))
        if n:
            findings[name] += n

    if re.search(
        r"(?im)^\s*-----BEGIN SSH HOST KEY KEYS-----|^\s*-----END SSH HOST KEY KEYS-----",
        text,
    ):
        findings["ssh_host_key_bundle"] += 1

    for m in URL_CRED.finditer(text):
        value = m.group(2).strip().lower()
        if value not in SAFE_VALUES and not value.startswith("[redacted"):
            findings["url_credentials"] += 1

    for m in SECRET_ASSIGNMENT.finditer(text):
        value = m.group("value").strip().strip("\"'").strip().lower()
        if value not in SAFE_VALUES and not value.startswith("[redacted"):
            findings["possible_secret_assignment"] += 1
    return findings

def allocate(total, groups):
    """Proportional largest-remainder allocation; deterministic by source name."""
    sizes = {k: len(v) for k, v in groups.items()}
    total_available = sum(sizes.values())
    if total > total_available:
        raise ValueError(f"Requested {total} samples, only {total_available} available")
    exact = {k: total * n / total_available for k, n in sizes.items()}
    quotas = {k: int(exact[k]) for k in sizes}
    remaining = total - sum(quotas.values())
    order = sorted(sizes, key=lambda k: (-(exact[k] - quotas[k]), k))
    for k in order[:remaining]:
        quotas[k] += 1
    return quotas

def write_sample(path, split, selected, manifest_rows):
    with path.open("w", encoding="utf-8") as f:
        f.write("CPT v3.2.9 — MANUAL REVIEW SAMPLE\n")
        f.write(f"Seed: {SEED} | Split: {split} | Records: {len(selected)}\n")
        f.write("Review: technical accuracy, coherence, extraction quality, relevance, secrets.\n")
        f.write("=" * 100 + "\n")
        for index, record in selected:
            row = manifest_rows[index - 1]
            f.write(
                f"\nSPLIT={split.upper()} | RECORD={index} | "
                f"SOURCE={row.get('source')} | PAGE={row.get('page')} | "
                f"TOKENS={row.get('token_count')}\n"
            )
            f.write("-" * 100 + "\n")
            f.write(record["text"].rstrip() + "\n")
            f.write("=" * 100 + "\n")

def main():
    for p in (TRAIN, VALID, MANIFEST):
        if not p.is_file():
            raise FileNotFoundError(p)

    train, valid = load_jsonl(TRAIN), load_jsonl(VALID)
    manifest = load_manifest()
    by_split = defaultdict(list)
    for row in manifest:
        by_split[row.get("split")].append(row)

    checks = {
        "manifest_total_matches": len(manifest) == len(train) + len(valid),
        "train_manifest_count": len(by_split["train"]) == len(train),
        "valid_manifest_count": len(by_split["valid"]) == len(valid),
    }

    print(f"DATASET: {DATA}")
    print(f"TRAIN={len(train):,} VALID={len(valid):,} MANIFEST={len(manifest):,}")

    # Verify sequential manifest indexes and content hashes.
    for split, records in (("train", train), ("valid", valid)):
        rows = by_split[split]
        ok = len(rows) == len(records)
        for i, (record, row) in enumerate(zip(records, rows), 1):
            digest = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
            if row.get("record_index") != i or row.get("text_sha256") != digest:
                ok = False
                print(f"MANIFEST MISMATCH: {split} record {i}")
                break
        checks[f"{split}_manifest_hashes_and_indexes"] = ok

    # Security scan. Results are diagnostic; values are never printed.
    findings = Counter()
    for split, records in (("train", train), ("valid", valid)):
        split_findings = Counter()
        for record in records:
            split_findings.update(security_scan(record["text"]))
        findings.update(split_findings)
        print(f"{split.upper()} security findings: {dict(split_findings)}")

    # Exact duplicate scan; do not remove automatically.
    hashes = {"train": defaultdict(list), "valid": defaultdict(list)}
    for split, records in (("train", train), ("valid", valid)):
        for i, record in enumerate(records, 1):
            digest = hashlib.sha256(record["text"].encode("utf-8")).hexdigest()
            hashes[split][digest].append(i)
    dup_train = [v for v in hashes["train"].values() if len(v) > 1]
    dup_valid = [v for v in hashes["valid"].values() if len(v) > 1]
    cross = set(hashes["train"]) & set(hashes["valid"])

    print("\nEXACT DUPLICATES (report only)")
    print(f"Train groups: {len(dup_train)}")
    print(f"Validation groups: {len(dup_valid)}")
    print(f"Train/validation shared hashes: {len(cross)}")
    for group in dup_train:
        print(f"  TRAIN records: {group}")

    # Build reproducible stratified sample by source and split.
    rng = random.Random(SEED)
    selected_by_split = {}
    for split, records, target in (
        ("train", train, TRAIN_SAMPLE_SIZE),
        ("valid", valid, VALID_SAMPLE_SIZE),
    ):
        source_groups = defaultdict(list)
        for index, record in enumerate(records, 1):
            source = by_split[split][index - 1].get("source", "UNKNOWN")
            source_groups[source].append((index, record))
        quotas = allocate(target, source_groups)
        selected = []
        for source in sorted(source_groups):
            selected.extend(rng.sample(source_groups[source], quotas[source]))
        selected.sort(key=lambda x: x[0])
        selected_by_split[split] = selected

    train_sample = DATA / "manual_review_train_v1.txt"
    valid_sample = DATA / "manual_review_valid_v1.txt"
    write_sample(train_sample, "train", selected_by_split["train"], by_split["train"])
    write_sample(valid_sample, "valid", selected_by_split["valid"], by_split["valid"])

    sample_manifest = {
        "dataset": "mlx_data_7b_v3_2_9",
        "seed": SEED,
        "train_sample_size": len(selected_by_split["train"]),
        "valid_sample_size": len(selected_by_split["valid"]),
        "train_records": [i for i, _ in selected_by_split["train"]],
        "valid_records": [i for i, _ in selected_by_split["valid"]],
        "files": [train_sample.name, valid_sample.name],
    }
    sample_json = DATA / "manual_review_sample_manifest_v1.json"
    sample_json.write_text(json.dumps(sample_manifest, indent=2), encoding="utf-8")

    print("\nMANUAL REVIEW SAMPLE")
    print(f"TRAIN: {train_sample} ({len(selected_by_split['train'])} records)")
    print(f"VALID: {valid_sample} ({len(selected_by_split['valid'])} records)")
    print(f"SAMPLE MANIFEST: {sample_json}")

    print("\nINTEGRITY CHECKS")
    for name, passed in checks.items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")

    print("\nNOTE: Duplicate and security findings are review signals, not automatic exclusions.")
    return 0 if all(checks.values()) else 2

if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"FATAL: {exc}")
        sys.exit(1)
