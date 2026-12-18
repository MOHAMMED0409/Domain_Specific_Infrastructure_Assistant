
#!/usr/bin/env python3

"""
Assignment 1A - CPT Dataset Preparation v3.2.8

Features:
- Whole-corpus credential sanitization.
- Standalone PEM private-key block removal.
- OpenSSL RSA private-key dump removal.
- Preservation of source and page markers during sanitization.
- Exact source/page parsing.
- Local Qwen 2.5 7B tokenization.
- 500-token chunks, minimum 80 tokens.
- Deterministic train/validation split by source and page groups.
- Independent security and structural audits.
- Source/page retention audit.
- Never overwrites previous dataset versions.

Output:
04_Continual_Pretraining/mlx_data_7b_v3_2_8/
"""

from pathlib import Path
from collections import Counter, defaultdict
import hashlib
import json
import re
import sys
import traceback

from transformers import AutoTokenizer


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

CORPUS_FILE = (
    ROOT / "02_Preprocessed_Data" / "cleaned_corpus_v2.txt"
)

TOKENIZER_PATH = (
    ROOT / "04_Continual_Pretraining" / "qwen2.5-7b-4bit"
)

OUTPUT_DIR = (
    ROOT / "04_Continual_Pretraining" / "mlx_data_7b_v3_2_8"
)

CHUNK_SIZE = 500
MIN_CHUNK_SIZE = 80

PAGE_GROUP_SIZE = 10
VALIDATION_MODULUS = 20
VALIDATION_BUCKET = 0

TRAIN_FILE = OUTPUT_DIR / "train.jsonl"
VALID_FILE = OUTPUT_DIR / "valid.jsonl"
REPORT_FILE = OUTPUT_DIR / "report.json"
AUDIT_FILE = OUTPUT_DIR / "security_audit.json"
MANIFEST_FILE = OUTPUT_DIR / "source_manifest.jsonl"


# ============================================================
# EXACT SOURCE AND PAGE MARKERS
# ============================================================

SOURCE_RE = re.compile(
    r"^===== SOURCE: (.+?) =====$",
    re.MULTILINE,
)

PAGE_RE = re.compile(
    r"^--- PAGE (\d+) ---$",
    re.MULTILINE,
)

# Preserve these lines whenever sanitization removes a block.
PRESERVED_MARKER_RE = re.compile(
    r"^(?:"
    r"===== SOURCE: .+? ====="
    r"|"
    r"--- PAGE \d+ ---"
    r")$",
    re.MULTILINE,
)


# ============================================================
# CREDENTIAL PATTERNS
# ============================================================

AWS_ACCESS_KEY_RE = re.compile(
    r"\b(?:AKIA|ASIA)[A-Z0-9]{16}\b"
)

BEARER_TOKEN_RE = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]{12,}"
)

URL_CREDENTIAL_RE = re.compile(
    r"(?i)(https?://[^/\s:@]+:)([^@\s/]+)@"
)

SECRET_ASSIGNMENT_RE = re.compile(
    r"""(?ix)
    (?P<key>
        \b(?:aws_secret_access_key|
        secret_access_key|
        client_secret|
        api_secret|
        api_key|
        access_token|
        refresh_token|
        password|
        passwd|
        pwd)\b
    )
    (?P<separator>\s*[:=]\s*)
    (?P<value>
        "(?:[^"\\]|\\.)*" |
        '(?:[^'\\]|\\.)*' |
        \[[^\]\r\n]*\] |
        [^\s"'`,;}\]]+
    )
    """
)

SAFE_PLACEHOLDERS = {
    "[REDACTED_SECRET]",
    "[VALUE_MASKED]",
    "[REDACTED]",
    "[REDACTED_URL_CREDENTIAL]",
    "[REDACTED_TOKEN]",
    "[REDACTED_AWS_ACCESS_KEY_ID]",
    "[REDACTED_TEMPORARY_PASSWORD]",
    "<REDACTED>",
    "<REDACTED_SECRET>",
    "REDACTED",
    "REDACTED_SECRET",
    "VALUE_MASKED",
}


# ============================================================
# PRIVATE KEY PATTERNS
# ============================================================

# Only standalone PEM marker lines qualify.
# Inline documentation references are handled separately.
PEM_PRIVATE_KEY_RE = re.compile(
    r"""
    ^[ \t]*
    -----BEGIN
    (?:RSA |EC |DSA |ENCRYPTED )?
    PRIVATE KEY-----
    [ \t]*\r?\n
    .*?
    ^[ \t]*
    -----END
    (?:RSA |EC |DSA |ENCRYPTED )?
    PRIVATE KEY-----
    [ \t]*(?:\r?\n|$)
    """,
    re.MULTILINE | re.DOTALL | re.VERBOSE,
)

# OpenSSL RSA dumps are sanitized by a bounded line-state parser below.
# Do NOT use a cross-page regular expression here: it can consume unrelated
# documentation when the expected field sequence is incomplete.
OPENSSL_RSA_DUMP_RE = None

# Detect PEM marker strings even when PDF extraction inserted whitespace or
# line breaks inside the marker. Used by post-tokenization security audits.
PEM_MARKER_ANYWHERE_RE = re.compile(
    r"-{5}\s*(?:BEGIN|END)\s+"
    r"(?:(?:RSA|EC|DSA|ENCRYPTED|OPENSSH)\s+)?"
    r"PRIVATE\s+KEY\s*-{5}",
    re.IGNORECASE,
)

SSH_HOST_KEY_BLOCK_RE = re.compile(
    r"(?ims)^[ \t]*-----BEGIN SSH HOST KEY KEYS-----[ \t]*\r?\n"
    r".*?"
    r"^[ \t]*-----END SSH HOST KEY KEYS-----[ \t]*(?:\r?\n|$)"
)

CLOUD_INIT_CREDENTIAL_LINE_RE = re.compile(
    r"(?im)^.*(?:random password set for|password for the [`']?installer[`']? user|"
    r"installer user password|generated password for the installer).*$"
)

# Context-specific redaction for installer walkthroughs that disclose a
# temporary password in quoted prose rather than a password assignment.
TEMP_INSTALLER_PASSWORD_RE = re.compile(
    r"(?is)(temporary random password for the installation was created "
    r"and shared as well,.{0,350}?)([\"'])([^\"'\s]{8,})(\2)"
)


# Targeted patterns for the Ubuntu cloud-init installer transcript found during
# v3.2.7 manual review. These redact values only in explicit credential contexts:
#   1) a cloud-init log field "installer:<password>"
#   2) prose "The password you should use is '<password>'."
# Placeholders are allowed through the audit unchanged.
CLOUD_INIT_INSTALLER_VALUE_RE = re.compile(
    r"(?im)(^.*\bcloud-init\b.*?\binstaller\s*:\s*)([A-Za-z0-9._~+/=-]{8,}?)(?=ci-info\b|\s|$)"
)

INSTALLER_PASSWORD_PROSE_RE = re.compile(
    r"""(?is)(\bthe\s+password\s+you\s+should\s+use\s+is\s+)(["'])([^"'\r\n]{4,})(\2)"""
)


# Exact Amazon trademark disclaimer; only standalone chunks matching this
# normalized paragraph are discarded. Technical copyright/license headers
# and code examples are deliberately retained.
AMAZON_TRADEMARK_DISCLAIMER = re.sub(r"\s+", " ", (
    "Amazon's trademarks and trade dress may not be used in connection with any "
    "product or service that is not Amazon's, in any manner that is likely to "
    "cause confusion among customers, or in any manner that disparages or "
    "discredits Amazon. All other trademarks not owned by Amazon are the "
    "property of their respective owners, who may or may not be affiliated "
    "with, connected to, or sponsored by Amazon."
)).strip().casefold()



# ============================================================
# HELPERS
# ============================================================

def preserve_markers_in_removed_block(match, replacement):
    """
    Replace sensitive material but preserve every source/page
    marker contained within the matched block.

    This is important when a private-key block crosses PDF
    page boundaries.
    """

    original = match.group(0)

    markers = PRESERVED_MARKER_RE.findall(original)

    if not markers:
        return replacement

    return (
        replacement
        + "\n"
        + "\n".join(markers)
        + "\n"
    )


def normalize_assignment_value(value):
    value = value.strip()

    if (
        len(value) >= 2
        and value[0] == value[-1]
        and value[0] in ("'", '"')
    ):
        value = value[1:-1]

    return value.strip()


def is_safe_placeholder(value):
    value = normalize_assignment_value(value)

    if value in SAFE_PLACEHOLDERS:
        return True

    # Environment variable references.
    if value.startswith("${") and value.endswith("}"):
        return True

    if re.fullmatch(
        r"\$[A-Za-z_][A-Za-z0-9_]*",
        value,
    ):
        return True

    # Documentation placeholders.
    if (
        value.startswith("<")
        and value.endswith(">")
        and len(value) > 2
    ):
        return True

    if (
        value.startswith("[")
        and value.endswith("]")
    ):
        return True

    return False


def count_markers(text):
    source_counts = Counter(
        SOURCE_RE.findall(text)
    )

    page_counts = Counter()

    current_source = None

    for line in text.splitlines():

        source_match = re.fullmatch(
            r"===== SOURCE: (.+?) =====",
            line,
        )

        if source_match:
            current_source = source_match.group(1)
            continue

        page_match = re.fullmatch(
            r"--- PAGE (\d+) ---",
            line,
        )

        if page_match and current_source:
            page_counts[current_source] += 1

    return source_counts, page_counts



def remove_openssl_rsa_dumps_safely(text, stats):
    """
    Remove only a structurally complete OpenSSL RSA private-key dump.

    The parser:
      * starts only on a standalone `Private-Key: (N bit)` line;
      * requires the ordered RSA fields modulus, privateExponent, prime1,
        prime2, exponent1, exponent2, coefficient;
      * preserves source/page marker lines encountered inside the dump;
      * stops at the coefficient value, never scans into later documentation;
      * leaves incomplete/unrecognized blocks untouched for audit/manual review.
    """
    lines = text.splitlines(keepends=True)
    output = []
    i = 0
    required = [
        "modulus", "privateExponent", "prime1", "prime2",
        "exponent1", "exponent2", "coefficient",
    ]
    field_re = re.compile(r"^[ \t]*(" + "|".join(required) + r"):[ \t]*(?:\r?\n)?$", re.I)
    start_re = re.compile(r"^[ \t]*Private-Key:\s*\(\s*\d+\s+bit\s*\)\s*(?:\r?\n)?$", re.I)
    marker_re = re.compile(r"^(?:===== SOURCE: .+? =====|--- PAGE \d+ ---)\r?\n?$")
    hex_re = re.compile(r"^[ \t]*(?:[0-9a-fA-F]{2,}[ \t:]*)+(?:\r?\n)?$")

    while i < len(lines):
        if not start_re.match(lines[i]):
            output.append(lines[i])
            i += 1
            continue

        j = i + 1
        field_index = 0
        saw_coefficient = False
        coefficient_value_seen = False

        while j < len(lines):
            line = lines[j]

            # Never cross into another source section; page markers may be
            # preserved while the dump continues over PDF page boundaries.
            if SOURCE_RE.match(line.rstrip("\r\n")):
                break

            m = field_re.match(line)
            if m and m.group(1).lower() == required[field_index].lower():
                if required[field_index] == "coefficient":
                    saw_coefficient = True
                field_index += 1
                j += 1
                if saw_coefficient:
                    # OpenSSL coefficient value is one or more indented hex
                    # continuation lines. Consume at least one such line.
                    while j < len(lines) and marker_re.match(lines[j]):
                        j += 1
                    if j < len(lines) and hex_re.match(lines[j]):
                        coefficient_value_seen = True
                        j += 1
                        while j < len(lines) and hex_re.match(lines[j]):
                            j += 1
                    break
                continue

            # Page markers are allowed between fields and retained later.
            if marker_re.match(line):
                j += 1
                continue

            # Hex continuation lines belong to the current field.
            if hex_re.match(line):
                j += 1
                continue

            # A new Private-Key line or unrelated prose means malformed or
            # incomplete structure; leave this candidate untouched.
            if start_re.match(line) or line.strip():
                break

            # Blank lines are tolerated inside the dump.
            j += 1

        if field_index == len(required) and coefficient_value_seen:
            removed = lines[i:j]
            preserved = [
                ln for ln in removed
                if marker_re.match(ln)
            ]
            output.append("[OPENSSL_PRIVATE_KEY_DUMP_REMOVED]\n")
            output.extend(preserved)
            stats["openssl_rsa_dumps_removed"] += 1
            i = j
        else:
            # Do not risk deleting content unless the complete field sequence
            # and coefficient payload were positively identified.
            output.append(lines[i])
            i += 1

    return "".join(output)


# ============================================================
# SANITIZATION
# ============================================================

def sanitize_corpus(text):

    print("\n[1/9] Sanitizing complete corpus...")

    stats = Counter()

    # --------------------------------------------------------
    # 0. Remove explicitly delimited SSH host-key bundles.
    # These are generated host identity material, not useful
    # instructional content. Preserve page/source markers.
    # --------------------------------------------------------
    def ssh_block_replacement(match):
        stats["ssh_host_key_blocks_removed"] += 1
        return preserve_markers_in_removed_block(
            match, "[SSH_HOST_KEY_MATERIAL_REMOVED]"
        )

    text = SSH_HOST_KEY_BLOCK_RE.sub(ssh_block_replacement, text)

    # Redact cloud-init lines that disclose installer-password
    # generation/output. Keep surrounding troubleshooting context.
    text, count = CLOUD_INIT_CREDENTIAL_LINE_RE.subn(
        "[CLOUD_INIT_CREDENTIAL_OUTPUT_REDACTED]", text
    )
    stats["cloud_init_credential_lines_redacted"] = count

    def installer_password_replacement(match):
        stats["temporary_installer_passwords_redacted"] += 1
        return (
            match.group(1)
            + match.group(2)
            + "[REDACTED_TEMPORARY_PASSWORD]"
            + match.group(4)
        )

    text = TEMP_INSTALLER_PASSWORD_RE.sub(
        installer_password_replacement, text
    )


    # Redact cloud-init installer log values and explicit SSH walkthrough
    # password prose discovered in the v3.2.7 manual security review.
    def cloud_init_installer_replacement(match):
        stats["cloud_init_installer_password_values_redacted"] += 1
        return match.group(1) + "[REDACTED_TEMPORARY_PASSWORD]"

    text = CLOUD_INIT_INSTALLER_VALUE_RE.sub(
        cloud_init_installer_replacement, text
    )

    def installer_prose_replacement(match):
        stats["installer_password_prose_values_redacted"] += 1
        return (
            match.group(1)
            + match.group(2)
            + "[REDACTED_TEMPORARY_PASSWORD]"
            + match.group(4)
        )

    text = INSTALLER_PASSWORD_PROSE_RE.sub(
        installer_prose_replacement, text
    )

    # --------------------------------------------------------
    # 1. Remove complete standalone PEM blocks, preserving page
    #    and source markers. Never let an unmatched BEGIN consume
    #    the remainder of the corpus.
    # --------------------------------------------------------

    lines = text.splitlines(keepends=True)
    output = []
    in_pem = False
    pem_type = None
    pem_buffer = []
    marker_line_re = re.compile(
        r"^(?:===== SOURCE: .+? =====|--- PAGE \d+ ---)\r?\n?$"
    )
    pem_begin_re = re.compile(
        r"^[ \t]*-----BEGIN (RSA |EC |DSA |ENCRYPTED |OPENSSH )?PRIVATE KEY-----[ \t]*(?:\r?\n)?$"
    )
    pem_end_re = re.compile(
        r"^[ \t]*-----END (RSA |EC |DSA |ENCRYPTED |OPENSSH )?PRIVATE KEY-----[ \t]*(?:\r?\n)?$"
    )

    for line in lines:
        if not in_pem:
            if pem_begin_re.match(line):
                in_pem = True
                pem_type = pem_begin_re.match(line).group(1) or ""
                pem_buffer = [line]
            else:
                output.append(line)
            continue

        # Preserve structural markers even when they occur inside a PEM block.
        if marker_line_re.match(line):
            pem_buffer.append(line)
            continue

        end_match = pem_end_re.match(line)
        if end_match and (end_match.group(1) or "") == pem_type:
            pem_buffer.append(line)
            output.append("[PRIVATE_KEY_BLOCK_REMOVED]\n")
            output.extend(x for x in pem_buffer if marker_line_re.match(x))
            stats["pem_private_key_blocks_removed"] += 1
            in_pem = False
            pem_type = None
            pem_buffer = []
        else:
            pem_buffer.append(line)

    if in_pem:
        # Incomplete PEM block: preserve its contents for audit instead of
        # deleting potentially large amounts of unrelated corpus text.
        output.extend(pem_buffer)
        stats["incomplete_pem_blocks_preserved"] += 1

    text = "".join(output)
    if stats.get("incomplete_pem_blocks_preserved", 0):
        raise RuntimeError(
            "An incomplete standalone PEM private-key block was found. "
            "It was preserved rather than risking corpus deletion; "
            "manual inspection is required before dataset preparation."
        )

    # --------------------------------------------------------
    # 2. Remove only positively identified, complete OpenSSL RSA
    #    private-key dumps with a bounded parser.
    # --------------------------------------------------------
    text = remove_openssl_rsa_dumps_safely(text, stats)

    # --------------------------------------------------------
    # 3. Replace inline PEM marker strings.
    #
    # These are documentation references, not standalone
    # PEM blocks. Replace only the marker text.
    # --------------------------------------------------------

    inline_markers = [
        "-----BEGIN RSA PRIVATE KEY-----",
        "-----END RSA PRIVATE KEY-----",
        "-----BEGIN PRIVATE KEY-----",
        "-----END PRIVATE KEY-----",
        "-----BEGIN EC PRIVATE KEY-----",
        "-----END EC PRIVATE KEY-----",
        "-----BEGIN DSA PRIVATE KEY-----",
        "-----END DSA PRIVATE KEY-----",
        "-----BEGIN ENCRYPTED PRIVATE KEY-----",
        "-----BEGIN OPENSSH PRIVATE KEY-----",
        "-----END ENCRYPTED PRIVATE KEY-----",
        "-----END OPENSSH PRIVATE KEY-----",
    ]

    for marker in inline_markers:

        count = text.count(marker)

        if count:
            text = text.replace(
                marker,
                "[PRIVATE_KEY_MARKER_REDACTED]",
            )

        stats["inline_private_markers_replaced"] += count

    # PDF extraction can wrap a PEM marker across physical lines, for example:
    #   -----
    #   END RSA PRIVATE KEY-----
    # Replace these variants before chunk normalization can join them back.
    # This is deliberately limited to recognizable PEM marker phrases.
    wrapped_pem_marker_re = re.compile(
        r"-{5}\s*(?:BEGIN|END)\s+"
        r"(?:(?:RSA|EC|DSA|ENCRYPTED|OPENSSH)\s+)?"
        r"PRIVATE\s+KEY\s*-{5}",
        re.IGNORECASE,
    )
    text, wrapped_count = wrapped_pem_marker_re.subn(
        "[PRIVATE_KEY_MARKER_REDACTED]",
        text,
    )
    stats["wrapped_private_markers_replaced"] = wrapped_count

    # --------------------------------------------------------
    # 4. Redact AWS access key IDs.
    # --------------------------------------------------------

    text, count = AWS_ACCESS_KEY_RE.subn(
        "[REDACTED_AWS_ACCESS_KEY_ID]",
        text,
    )

    stats["aws_access_key_ids_redacted"] = count

    # --------------------------------------------------------
    # 5. Redact bearer tokens.
    # --------------------------------------------------------

    text, count = BEARER_TOKEN_RE.subn(
        "Bearer [REDACTED_TOKEN]",
        text,
    )

    stats["bearer_tokens_redacted"] = count

    # --------------------------------------------------------
    # 6. Redact URL credentials.
    # --------------------------------------------------------

    def url_replacement(match):
        stats["url_credentials_redacted"] += 1

        return (
            match.group(1)
            + "[REDACTED_URL_CREDENTIAL]@"
        )

    text = URL_CREDENTIAL_RE.sub(
        url_replacement,
        text,
    )

    # --------------------------------------------------------
    # 7. Redact secret assignments.
    # --------------------------------------------------------

    def assignment_replacement(match):

        key = match.group("key")
        separator = match.group("separator")
        raw_value = match.group("value")

        value = normalize_assignment_value(raw_value)

        if is_safe_placeholder(value):
            return match.group(0)

        stats["secret_assignments_redacted"] += 1

        return (
            key
            + separator
            + "[REDACTED_SECRET]"
        )

    text = SECRET_ASSIGNMENT_RE.sub(
        assignment_replacement,
        text,
    )

    print("Sanitization results:")

    for key, value in sorted(stats.items()):
        print(f"  {key}: {value}")

    return text, stats


# ============================================================
# SOURCE AND PAGE PARSING
# ============================================================

def parse_corpus(text):

    print("\n[2/9] Parsing exact source/page markers...")

    source_matches = list(
        SOURCE_RE.finditer(text)
    )

    if not source_matches:
        raise RuntimeError(
            "No exact source markers found."
        )

    pages = []
    marker_counts = Counter()
    empty_pages = Counter()

    for source_index, source_match in enumerate(
        source_matches
    ):

        source_name = source_match.group(1).strip()

        section_start = source_match.end()

        section_end = (
            source_matches[source_index + 1].start()
            if source_index + 1 < len(source_matches)
            else len(text)
        )

        section = text[section_start:section_end]

        page_matches = list(
            PAGE_RE.finditer(section)
        )

        for page_index, page_match in enumerate(
            page_matches
        ):

            page_number = int(
                page_match.group(1)
            )

            marker_counts[source_name] += 1

            content_start = page_match.end()

            content_end = (
                page_matches[page_index + 1].start()
                if page_index + 1 < len(page_matches)
                else len(section)
            )

            page_content = section[
                content_start:content_end
            ].strip()

            if not page_content:
                empty_pages[source_name] += 1
                continue

            pages.append({
                "source": source_name,
                "page": page_number,
                "text": page_content,
            })

    print("Page marker counts:")

    for source, count in sorted(marker_counts.items()):
        print(f"  {source}: {count}")

    print(f"Non-empty pages: {len(pages):,}")

    print(
        "Empty pages:",
        sum(empty_pages.values()),
    )

    return pages, marker_counts, empty_pages


# ============================================================
# TOKENIZER
# ============================================================

def load_tokenizer():

    print("\n[3/9] Loading local Qwen tokenizer...")

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(
            f"Tokenizer not found: {TOKENIZER_PATH}"
        )

    tokenizer = AutoTokenizer.from_pretrained(
        str(TOKENIZER_PATH),
        local_files_only=True,
        trust_remote_code=True,
    )

    print("Tokenizer loaded.")

    return tokenizer


# ============================================================
# CHUNK CREATION
# ============================================================

def normalize_page_text(text):
    """
    Conservative OCR normalization.
    Join words split by a hyphen at a line break, but do not rewrite
    ordinary line breaks, commands, identifiers, flags, or version strings.
    """
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"(?<=[A-Za-z]{2})-\n(?=[a-z]{2})", "", text)
    return text.strip()


def split_into_units(text):
    """
    Split page text into paragraph-like units while keeping fenced code
    blocks and contiguous command/code regions together when possible.
    """
    lines = text.splitlines()
    units = []
    current = []
    in_fence = False

    def flush():
        nonlocal current
        value = "\n".join(current).strip()
        if value:
            units.append(value)
        current = []

    for line in lines:
        stripped = line.strip()

        if stripped.startswith("```") or stripped.startswith("<code"):
            if current and not in_fence:
                flush()
            current.append(line)
            in_fence = not in_fence if stripped.startswith("```") else in_fence
            continue

        if not stripped and not in_fence:
            flush()
            continue

        current.append(line)

    flush()
    return units


def is_standalone_amazon_disclaimer(text):
    normalized = re.sub(r"\s+", " ", text).strip().casefold()
    return normalized == AMAZON_TRADEMARK_DISCLAIMER


def create_chunks(pages, tokenizer):
    print("\n[4/9] Creating paragraph- and code-aware token chunks...")

    chunks = []
    total_tokens = 0
    short_chunks = 0
    oversized_units_split = 0
    trademark_disclaimer_chunks_discarded = 0

    for page in pages:
        normalized = normalize_page_text(page["text"])
        units = split_into_units(normalized)

        pending_ids = []

        def emit(token_ids):
            nonlocal short_chunks
            if not token_ids:
                return
            if len(token_ids) < MIN_CHUNK_SIZE:
                short_chunks += 1
                return
            chunk_text = tokenizer.decode(
                token_ids, skip_special_tokens=True
            ).strip()
            if not chunk_text:
                short_chunks += 1
                return
            chunks.append({
                "source": page["source"],
                "page": page["page"],
                "text": chunk_text,
                "token_count": len(token_ids),
            })

        for unit in units:
            if is_standalone_amazon_disclaimer(unit):
                trademark_disclaimer_chunks_discarded += 1
                continue

            unit_ids = tokenizer.encode(unit, add_special_tokens=False)
            total_tokens += len(unit_ids)
            if not unit_ids:
                continue

            # If an individual paragraph/code block is larger than the
            # maximum, split it at line boundaries first; only fall back
            # to token windows for a single exceptionally long line.
            pieces = [unit_ids]
            if len(unit_ids) > CHUNK_SIZE:
                oversized_units_split += 1
                pieces = []
                line_buffer = []
                for line in unit.splitlines():
                    line_ids = tokenizer.encode(line, add_special_tokens=False)
                    if len(line_buffer) + len(line_ids) > CHUNK_SIZE and line_buffer:
                        pieces.append(line_buffer)
                        line_buffer = []
                    if len(line_ids) > CHUNK_SIZE:
                        if line_buffer:
                            pieces.append(line_buffer)
                            line_buffer = []
                        for start in range(0, len(line_ids), CHUNK_SIZE):
                            pieces.append(line_ids[start:start + CHUNK_SIZE])
                    else:
                        line_buffer.extend(line_ids)
                if line_buffer:
                    pieces.append(line_buffer)

            for piece in pieces:
                if len(piece) > CHUNK_SIZE:
                    # Defensive fallback; should only occur for pathological
                    # tokenizer/line behaviour.
                    for start in range(0, len(piece), CHUNK_SIZE):
                        sub = piece[start:start + CHUNK_SIZE]
                        if pending_ids and len(pending_ids) + len(sub) > CHUNK_SIZE:
                            emit(pending_ids)
                            pending_ids = []
                        if len(sub) == CHUNK_SIZE:
                            emit(sub)
                        else:
                            pending_ids.extend(sub)
                    continue

                if pending_ids and len(pending_ids) + len(piece) > CHUNK_SIZE:
                    emit(pending_ids)
                    pending_ids = []
                pending_ids.extend(piece)

        if pending_ids:
            emit(pending_ids)

    print(f"Total source tokens: {total_tokens:,}")
    print(f"Retained chunks: {len(chunks):,}")
    print(f"Short chunks discarded: {short_chunks:,}")
    print(f"Oversized paragraph/code units split: {oversized_units_split:,}")
    print(f"Standalone Amazon trademark disclaimer chunks discarded: {trademark_disclaimer_chunks_discarded:,}")
    return chunks, total_tokens, short_chunks, trademark_disclaimer_chunks_discarded


# ============================================================
# DETERMINISTIC DATA SPLIT
# ============================================================

def split_chunks(chunks):

    print("\n[5/9] Splitting train and validation data...")

    train = []
    valid = []

    group_assignments = defaultdict(set)

    for chunk in chunks:

        group_number = (
            chunk["page"] // PAGE_GROUP_SIZE
        )

        group_key = (
            f"{chunk['source']}:{group_number}"
        )

        digest = hashlib.sha256(
            group_key.encode("utf-8")
        ).hexdigest()

        bucket = (
            int(digest[:16], 16)
            % VALIDATION_MODULUS
        )

        if bucket == VALIDATION_BUCKET:
            valid.append(chunk)
            group_assignments[group_key].add("valid")
        else:
            train.append(chunk)
            group_assignments[group_key].add("train")

    overlap = [
        key
        for key, values in group_assignments.items()
        if len(values) > 1
    ]

    train_tokens = sum(
        item["token_count"] for item in train
    )

    valid_tokens = sum(
        item["token_count"] for item in valid
    )

    total = train_tokens + valid_tokens

    ratio = (
        valid_tokens / total * 100
        if total
        else 0
    )

    print(f"Training chunks: {len(train):,}")
    print(f"Validation chunks: {len(valid):,}")
    print(f"Training tokens: {train_tokens:,}")
    print(f"Validation tokens: {valid_tokens:,}")
    print(f"Validation ratio: {ratio:.2f}%")
    print(f"Overlapping groups: {len(overlap)}")

    return (
        train,
        valid,
        train_tokens,
        valid_tokens,
        ratio,
        len(overlap),
    )


# ============================================================
# JSONL WRITING
# ============================================================

def write_jsonl(path, records):

    with path.open(
        "w",
        encoding="utf-8",
    ) as file:

        for record in records:

            file.write(
                json.dumps(
                    {"text": record["text"]},
                    ensure_ascii=False,
                )
                + "\n"
            )


def write_source_manifest(path, train, valid):
    """Write provenance without duplicating training text."""
    import hashlib

    with path.open("w", encoding="utf-8") as f:
        for split_name, records in (("train", train), ("valid", valid)):
            for index, record in enumerate(records, 1):
                digest = hashlib.sha256(
                    record["text"].encode("utf-8")
                ).hexdigest()
                row = {
                    "split": split_name,
                    "record_index": index,
                    "source": record["source"],
                    "page": record["page"],
                    "token_count": record["token_count"],
                    "text_sha256": digest,
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


# ============================================================
# SECURITY AUDIT
# ============================================================

def audit_text(text):

    findings = Counter()

    # AWS access key IDs.
    count = len(AWS_ACCESS_KEY_RE.findall(text))
    if count:
        findings["aws_access_key_id"] = count

    # Any recognizable PEM marker remaining after sanitization is a finding.
    # This catches standalone, inline, OpenSSH, and PDF-line-wrapped variants.
    for match in PEM_MARKER_ANYWHERE_RE.finditer(text):
        marker = re.sub(r"\s+", " ", match.group(0)).upper()
        if "BEGIN" in marker:
            findings["private_key_begin_marker"] += 1
        else:
            findings["private_key_end_marker"] += 1

    # SSH host-key bundles must not remain in the training corpus.
    if re.search(
        r"(?im)^[ \t]*-----BEGIN SSH HOST KEY KEYS-----",
        text,
    ) or re.search(
        r"(?im)^[ \t]*-----END SSH HOST KEY KEYS-----",
        text,
    ):
        findings["ssh_host_key_material"] += 1

    # Unredacted cloud-init installer password disclosure language.
    if CLOUD_INIT_CREDENTIAL_LINE_RE.search(text):
        findings["cloud_init_credential_output"] += 1

    # The contextual phrase followed by a quoted value indicates that a
    # temporary installer password may still be exposed.
    for match in TEMP_INSTALLER_PASSWORD_RE.finditer(text):
        if match.group(3) != "[REDACTED_TEMPORARY_PASSWORD]":
            findings["temporary_installer_password"] += 1

    # Actual bearer tokens.
    count = len(BEARER_TOKEN_RE.findall(text))
    if count:
        findings["bearer_token"] = count

    # URL credentials: allow only the exact redaction marker.
    for match in URL_CREDENTIAL_RE.finditer(text):

        value = match.group(2)

        if value == "[REDACTED_URL_CREDENTIAL]":
            continue

        findings["url_credentials"] += 1

    # Secret assignments: allow known placeholders.
    for match in SECRET_ASSIGNMENT_RE.finditer(text):

        value = normalize_assignment_value(
            match.group("value")
        )

        if is_safe_placeholder(value):
            continue

        findings["secret_assignment"] += 1

    return findings


def run_security_audit(train, valid, sanitized_corpus_text):

    print("\n[6/9] Running security audit...")

    results = {}
    all_passed = True

    corpus_findings = audit_text(sanitized_corpus_text)
    corpus_passed = not bool(corpus_findings)
    results["sanitized_corpus"] = {
        "passed": corpus_passed,
        "findings": dict(corpus_findings),
    }
    print(
        "\nSANITIZED CORPUS audit: "
        + ("PASS" if corpus_passed else "FAIL")
    )
    if corpus_findings:
        for key, count in sorted(corpus_findings.items()):
            print(f"  {key}: {count}")
        all_passed = False
    else:
        print("  No security findings.")

    for name, records in (
        ("train", train),
        ("valid", valid),
    ):

        findings = Counter()

        for record in records:
            findings.update(
                audit_text(record["text"])
            )

        passed = not bool(findings)

        results[name] = {
            "passed": passed,
            "record_count": len(records),
            "findings": dict(findings),
        }

        if not passed:
            all_passed = False

        print(f"\n{name.upper()} audit: {'PASS' if passed else 'FAIL'}")

        if findings:
            for key, count in sorted(findings.items()):
                print(f"  {key}: {count}")
        else:
            print("  No security findings.")

    return results, all_passed


# ============================================================
# STRUCTURAL AND RETENTION AUDIT
# ============================================================

def run_structural_audit(
    train,
    valid,
    overlap_count,
    original_source_counts,
    sanitized_source_counts,
    original_page_counts,
    sanitized_page_counts,
    parsed_page_counts,
    pages,
):
    print("\n[7/9] Running structural and retention audits...")

    checks = {
        "train_not_empty": bool(train),
        "valid_not_empty": bool(valid),
        "no_group_overlap": overlap_count == 0,
        "train_chunk_sizes_valid": all(
            MIN_CHUNK_SIZE <= item["token_count"] <= CHUNK_SIZE
            for item in train
        ),
        "valid_chunk_sizes_valid": all(
            MIN_CHUNK_SIZE <= item["token_count"] <= CHUNK_SIZE
            for item in valid
        ),
        "all_records_have_text": all(
            isinstance(item["text"], str) and bool(item["text"].strip())
            for item in train + valid
        ),
        "source_marker_counts_preserved": (
            original_source_counts == sanitized_source_counts
        ),
        "page_marker_counts_preserved": (
            original_page_counts == sanitized_page_counts == parsed_page_counts
        ),
        "all_expected_sources_present": (
            set(original_source_counts) == set(parsed_page_counts)
        ),
    }

    print("\nPage marker comparison:")
    for source in sorted(original_page_counts):
        print(
            f"  {source}: "
            f"original={original_page_counts[source]}, "
            f"sanitized={sanitized_page_counts[source]}, "
            f"parsed={parsed_page_counts[source]}"
        )

    print("\nNon-empty page counts by source:")
    non_empty_by_source = Counter(page["source"] for page in pages)
    for source in sorted(original_page_counts):
        print(
            f"  {source}: non_empty={non_empty_by_source[source]}, "
            f"empty={original_page_counts[source] - non_empty_by_source[source]}"
        )

    for name, passed in checks.items():
        print(f"  {name}: {'PASS' if passed else 'FAIL'}")

    return {
        "passed": all(checks.values()),
        "checks": checks,
        "page_marker_counts": {
            source: {
                "original": original_page_counts[source],
                "sanitized": sanitized_page_counts[source],
                "parsed": parsed_page_counts[source],
            }
            for source in original_page_counts
        },
        "non_empty_pages": len(pages),
        "non_empty_pages_by_source": dict(non_empty_by_source),
    }


# ============================================================
# REPORTS
# ============================================================

def save_reports(
    sanitization_stats,
    pages,
    train,
    valid,
    total_tokens,
    short_chunks,
    trademark_disclaimer_chunks_discarded,
    train_tokens,
    valid_tokens,
    validation_ratio,
    security_results,
    structural_results,
    approved,
):

    report = {
        "dataset_version": "v3.2.8",

        "input_corpus": str(CORPUS_FILE),

        "tokenizer": str(TOKENIZER_PATH),

        "output_directory": str(OUTPUT_DIR),

        "configuration": {
            "chunk_size": CHUNK_SIZE,
            "minimum_chunk_size": MIN_CHUNK_SIZE,
            "chunking_strategy": "paragraph_and_code_aware_no_overlap",
            "ocr_normalization": "conservative_line_end_dehyphenation",
            "page_group_size": PAGE_GROUP_SIZE,
            "validation_modulus": VALIDATION_MODULUS,
            "validation_bucket": VALIDATION_BUCKET,
            "content_policy": "Remove only exact standalone Amazon trademark disclaimer chunks; retain technical copyright/license headers and Linux troubleshooting content for manual review.",
        },

        "sanitization": dict(sanitization_stats),

        "corpus": {
            "non_empty_pages": len(pages),
            "source_token_count": total_tokens,
        },

        "dataset": {
            "training_records": len(train),
            "validation_records": len(valid),
            "training_tokens": train_tokens,
            "validation_tokens": valid_tokens,
            "validation_token_ratio_percent": round(
                validation_ratio,
                3,
            ),
            "short_chunks_discarded": short_chunks,
            "standalone_amazon_trademark_disclaimer_chunks_discarded": trademark_disclaimer_chunks_discarded,
        },

        "security_audit": security_results,

        "structural_audit": structural_results,

        "approved_for_training": approved,
    }

    REPORT_FILE.write_text(
        json.dumps(
            report,
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )

    AUDIT_FILE.write_text(
        json.dumps(
            {
                "dataset_version": "v3.2.8",
                "security_audit": security_results,
                "structural_audit": structural_results,
                "approved_for_training": approved,
            },
            indent=4,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 65)
    print("Assignment 1A - CPT Dataset Preparation v3.2.8")
    print("=" * 65)

    # --------------------------------------------------------
    # Input validation.
    # --------------------------------------------------------

    if not CORPUS_FILE.exists():
        raise FileNotFoundError(CORPUS_FILE)

    if not TOKENIZER_PATH.exists():
        raise FileNotFoundError(TOKENIZER_PATH)

    if OUTPUT_DIR.exists():
        raise FileExistsError(
            f"Output directory already exists:\n{OUTPUT_DIR}\n"
            "Existing dataset will not be overwritten."
        )

    # --------------------------------------------------------
    # Read corpus.
    # --------------------------------------------------------

    print("\nReading corpus...")

    original_text = CORPUS_FILE.read_text(
        encoding="utf-8",
        errors="strict",
    )

    print(f"Corpus characters: {len(original_text):,}")

    # Capture original source/page marker counts.
    original_source_counts, original_page_counts = (
        count_markers(original_text)
    )
    expected_pages = {
        "AWS_EC2_User_Guide.txt": 4226,
        "AWS_RDS_User_Guide.txt": 6633,
        "AWS_S3_User_Guide.txt": 4049,
        "Ubuntu_Server_Guide.txt": 1212,
    }
    if dict(original_page_counts) != expected_pages:
        raise RuntimeError(
            "Input corpus page-marker inventory differs from the audited "
            f"baseline. Found: {dict(original_page_counts)}"
        )

    # --------------------------------------------------------
    # Sanitize.
    # --------------------------------------------------------

    sanitized_text, sanitization_stats = (
        sanitize_corpus(original_text)
    )

    # Capture counts after sanitization.
    sanitized_source_counts, sanitized_page_counts = (
        count_markers(sanitized_text)
    )

    # --------------------------------------------------------
    # Stop immediately if sanitization damaged markers.
    # --------------------------------------------------------

    if original_source_counts != sanitized_source_counts:
        raise RuntimeError(
            "Source markers changed during sanitization. "
            "Dataset generation stopped."
        )

    if original_page_counts != sanitized_page_counts:
        raise RuntimeError(
            "Page markers changed during sanitization. "
            "Dataset generation stopped."
        )

    print("\nSource and page markers preserved.")

    # --------------------------------------------------------
    # Parse.
    # --------------------------------------------------------

    pages, parsed_page_counts, empty_pages = (
        parse_corpus(sanitized_text)
    )

    # A sanitizer must not silently erase most of the corpus. The known
    # source contains 16,120 pages; this guard catches catastrophic deletion.
    total_pages = sum(original_page_counts.values())
    retained_page_ratio = len(pages) / total_pages if total_pages else 0.0
    print(
        f"\nPage-content retention: {len(pages):,}/{total_pages:,} "
        f"({retained_page_ratio:.2%})"
    )
    if retained_page_ratio < 0.80:
        raise RuntimeError(
            "Unsafe page-content retention (<80%). "
            "Dataset generation stopped before tokenization/output."
        )

    # --------------------------------------------------------
    # Load tokenizer.
    # --------------------------------------------------------

    tokenizer = load_tokenizer()

    # --------------------------------------------------------
    # Tokenize and chunk.
    # --------------------------------------------------------

    chunks, total_tokens, short_chunks, trademark_disclaimer_chunks_discarded = (
        create_chunks(pages, tokenizer)
    )

    if not chunks:
        raise RuntimeError("No training chunks generated.")

    # --------------------------------------------------------
    # Split.
    # --------------------------------------------------------

    (
        train,
        valid,
        train_tokens,
        valid_tokens,
        validation_ratio,
        overlap_count,
    ) = split_chunks(chunks)

    # --------------------------------------------------------
    # Security audit.
    # --------------------------------------------------------

    security_results, security_passed = (
        run_security_audit(train, valid, sanitized_text)
    )

    # --------------------------------------------------------
    # Structural and page retention audit.
    # --------------------------------------------------------

    structural_results = run_structural_audit(
        train,
        valid,
        overlap_count,
        original_source_counts,
        sanitized_source_counts,
        original_page_counts,
        sanitized_page_counts,
        parsed_page_counts,
        pages,
    )

    structural_passed = structural_results["passed"]

    approved = (
        security_passed
        and structural_passed
    )

    if not approved:
        raise RuntimeError(
            "Security or structural audit failed. "
            "No dataset files were written."
        )

    # --------------------------------------------------------
    # Create output only after all audits pass.
    # --------------------------------------------------------

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=False,
    )

    print("\n[8/9] Writing JSONL datasets...")

    write_jsonl(TRAIN_FILE, train)
    write_jsonl(VALID_FILE, valid)
    write_source_manifest(MANIFEST_FILE, train, valid)

    # --------------------------------------------------------
    # Reports.
    # --------------------------------------------------------

    save_reports(
        sanitization_stats,
        pages,
        train,
        valid,
        total_tokens,
        short_chunks,
        trademark_disclaimer_chunks_discarded,
        train_tokens,
        valid_tokens,
        validation_ratio,
        security_results,
        structural_results,
        approved,
    )

    # --------------------------------------------------------
    # Final.
    # --------------------------------------------------------

    print("\n[9/9] Final result")

    print("=" * 65)
    print(f"Output directory: {OUTPUT_DIR}")
    print(f"Source manifest: {MANIFEST_FILE}")
    print(f"Training records: {len(train):,}")
    print(f"Validation records: {len(valid):,}")
    print(f"Training tokens: {train_tokens:,}")
    print(f"Validation tokens: {valid_tokens:,}")

    print(
        "Security audit:",
        "PASS" if security_passed else "FAIL",
    )

    print(
        "Structural audit:",
        "PASS" if structural_passed else "FAIL",
    )

    print(
        "Overall:",
        "APPROVED FOR MANUAL REVIEW"
        if approved
        else "NOT APPROVED FOR TRAINING",
    )

    print("=" * 65)

    if not approved:
        sys.exit(2)


if __name__ == "__main__":

    try:
        main()

    except Exception as exc:
        print("\nFATAL ERROR:")
        print(str(exc))
        traceback.print_exc()
        sys.exit(1)
