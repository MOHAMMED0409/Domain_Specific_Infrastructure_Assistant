#!/usr/bin/env python3
"""Read-only final security, duplicate, and manifest audit for CPT v3.2.9."""
from pathlib import Path
from collections import defaultdict, Counter
import hashlib, json, re, sys

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_9"
FILES = {k: DATA / v for k, v in {
    "train": "train.jsonl", "valid": "valid.jsonl",
    "manifest": "source_manifest.jsonl"
}.items()}

AWS_KEY = re.compile(r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b")
BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}")
PEM = re.compile(r"-{5}\s*(?:BEGIN|END)\s+(?:(?:RSA|EC|DSA|ENCRYPTED|OPENSSH)\s+)?PRIVATE\s+KEY\s*-{5}", re.I)
URL_CRED = re.compile(r"(?i)(https?://[^/\s:@]+:)([^@\s/]+)@")
SECRET = re.compile(r"""(?ix)\b(?:aws_secret_access_key|secret_access_key|client_secret|api_secret|api_key|access_token|refresh_token|password|passwd|pwd)\b\s*[:=]\s*(?P<value>"(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*'|[^\s"'`,;}\]]+)""")
TEMP_PASS = re.compile(r'''(?i)(the\s+password\s+you\s+should\s+use\s+is\s+["'])([^"']+)(["'])''')
CLOUD_PASS = re.compile(r"(?im)^\s*cloud-init\b[^\n]*\binstaller:([^\s]+)")
SAFE = {"", "redacted", "redacted_secret", "value_masked", "[redacted]",
        "[redacted_secret]", "[value_masked]", "[redacted_url_credential]",
        "[redacted_token]", "[redacted_aws_access_key_id]",
        "[redacted_temporary_password]", "<redacted>", "<redacted_secret>",
        "password", "mypassword", "your_password", "example", "changeme",
        "xxxxx", "xxxx"}

def load_jsonl(path):
    out = []
    with path.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                raise ValueError(f"{path.name}: blank line {n}")
            obj = json.loads(line)
            if not isinstance(obj, dict) or not isinstance(obj.get("text"), str) or not obj["text"].strip():
                raise ValueError(f"{path.name}: missing/empty text at line {n}")
            out.append(obj)
    return out

def scan(text):
    c = Counter()
    for name, regex in (("aws_access_key_id", AWS_KEY), ("bearer_token", BEARER),
                        ("private_key_marker", PEM)):
        count = len(regex.findall(text))
        if count: c[name] += count
    if re.search(r"(?im)^\s*-----BEGIN SSH HOST KEY KEYS-----|^\s*-----END SSH HOST KEY KEYS-----", text):
        c["ssh_host_key_bundle"] += 1
    if CLOUD_PASS.search(text): c["cloud_init_installer_password_line"] += 1
    for m in TEMP_PASS.finditer(text):
        if m.group(2).strip() != "[REDACTED_TEMPORARY_PASSWORD]":
            c["installer_password_prose"] += 1
    for m in URL_CRED.finditer(text):
        if m.group(2).strip().lower() not in SAFE: c["url_credentials"] += 1
    for m in SECRET.finditer(text):
        value = m.group("value").strip().strip("\"'").lower()
        if value not in SAFE and not value.startswith("[redacted"):
            c["possible_secret_assignment"] += 1
    return c

def main():
    for p in FILES.values():
        if not p.is_file(): raise FileNotFoundError(p)
    train, valid = load_jsonl(FILES["train"]), load_jsonl(FILES["valid"])
    manifest = [json.loads(x) for x in FILES["manifest"].read_text(encoding="utf-8").splitlines() if x.strip()]
    by_split = defaultdict(list)
    for row in manifest: by_split[row.get("split")].append(row)

    checks = {"manifest_total_matches": len(manifest) == len(train) + len(valid)}
    print(f"DATASET: {DATA}")
    print(f"TRAIN={len(train):,} VALID={len(valid):,} MANIFEST={len(manifest):,}")

    for split, records in (("train", train), ("valid", valid)):
        rows = by_split[split]
        checks[f"{split}_manifest_count"] = len(rows) == len(records)
        ok = len(rows) == len(records)
        for i, (rec, row) in enumerate(zip(records, rows), 1):
            digest = hashlib.sha256(rec["text"].encode("utf-8")).hexdigest()
            if row.get("record_index") != i or row.get("text_sha256") != digest:
                print(f"MANIFEST MISMATCH: {split} record {i}")
                ok = False
                break
        checks[f"{split}_manifest_indices_and_hashes"] = ok

    exact = {"train": defaultdict(list), "valid": defaultdict(list)}
    security = Counter()
    for split, records in (("train", train), ("valid", valid)):
        for i, rec in enumerate(records, 1):
            digest = hashlib.sha256(rec["text"].encode("utf-8")).hexdigest()
            exact[split][digest].append(i)
            security.update(scan(rec["text"]))

    dup_train = [(h, ids) for h, ids in exact["train"].items() if len(ids) > 1]
    dup_valid = [(h, ids) for h, ids in exact["valid"].items() if len(ids) > 1]
    cross = set(exact["train"]) & set(exact["valid"])
    checks["no_exact_duplicates_in_train"] = not dup_train
    checks["no_exact_duplicates_in_valid"] = not dup_valid
    checks["no_exact_duplicates_across_splits"] = not cross
    checks["security_scan_no_findings"] = not security

    print("\nSECURITY FINDINGS")
    if security:
        for k, v in sorted(security.items()): print(f"  {k}: {v}")
        print("  Review context; documentation examples may be false positives.")
    else: print("  None detected by conservative pattern scan.")

    print("\nEXACT DUPLICATES")
    print(f"  train duplicate groups: {len(dup_train)}")
    print(f"  valid duplicate groups: {len(dup_valid)}")
    print(f"  train/valid shared hashes: {len(cross)}")
    for _, ids in (dup_train + dup_valid)[:10]: print(f"  repeated record indexes: {ids[:20]}")

    print("\nCHECKS")
    for k, v in checks.items(): print(f"  {k}: {'PASS' if v else 'FAIL'}")
    ok = all(checks.values())
    print("\n" + ("AUDIT PASS — proceed to final manual review." if ok else
                  "REVIEW REQUIRED — do not start CPT yet."))
    return 0 if ok else 2

if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e:
        print(f"FATAL: {e}")
        sys.exit(1)
