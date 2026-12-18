# Building and Fine-Tuning a Domain-Specific LLM: An End-to-End Pipeline from Continual Pre-Training to Instruction Fine-Tuning

**Domain:** IT Helpdesk and Incident Resolution Assistant — Specialized in Linux and AWS Infrastructure Troubleshooting

> [!IMPORTANT]
> **Experimental Research Project Notice:** This repository documents an end-to-end academic/engineering pipeline executed locally on Apple Silicon hardware (16 GB unified memory). Several stages—including Continual Pre-Training (CPT) validation (`val_batches = 2`), the 50-record instruction dataset (derived entirely from the Amazon EC2 User Guide), and the 5-scenario qualitative evaluation—are small-scale and preliminary. The resulting adapters are **not production-ready**, exhibit documented hallucinations and formatting artifacts in some scenarios, and **do not replace experienced infrastructure engineers**.

---

## Table of Contents

- [1. Project Overview](#1-project-overview)
- [2. Project Objectives](#2-project-objectives)
- [3. Hardware and Software Environment](#3-hardware-and-software-environment)
- [4. Dataset and Documentation Sources](#4-dataset-and-documentation-sources)
- [5. Continual Pre-Training Dataset](#5-continual-pre-training-dataset)
- [6. Continual Pre-Training Implementation](#6-continual-pre-training-implementation)
- [7. Instruction Dataset Preparation](#7-instruction-dataset-preparation)
- [8. Instruction Fine-Tuning Dataset Preparation](#8-instruction-fine-tuning-dataset-preparation)
- [9. LoRA-Based Instruction Fine-Tuning](#9-lora-based-instruction-fine-tuning)
- [10. Model Evaluation](#10-model-evaluation)
- [11. Project Directory Structure](#11-project-directory-structure)
- [12. Installation and Environment Setup](#12-installation-and-environment-setup)
- [13. End-to-End Execution Guide](#13-end-to-end-execution-guide)
- [14. Inference and Usage Instructions](#14-inference-and-usage-instructions)
- [15. Troubleshooting and Known Limitations](#15-troubleshooting-and-known-limitations)
- [16. Results and Conclusion](#16-results-and-conclusion)
- [17. Future Improvements](#17-future-improvements)
- [18. References](#18-references)

---

## 1. Project Overview

This project implements and documents an end-to-end local Large Language Model (LLM) adaptation pipeline for an **IT Helpdesk and Incident Resolution Assistant** targeting Linux server administration and AWS cloud infrastructure troubleshooting.

The target problem domain spans investigation and operational guidance across:

- Linux server administration and disk/service troubleshooting.
- AWS infrastructure and cloud services.
- Amazon EC2 (instance status checks, networking, EBS, recovery).
- Amazon RDS (managed databases, backups, connectivity).
- Amazon S3 (storage classes, bucket policies, access control).
- Kubernetes troubleshooting (e.g., `CrashLoopBackOff` investigation).
- Jenkins and CI/CD pipeline troubleshooting.
- Monitoring, logging, and infrastructure alerts (e.g., CloudWatch).
- Common infrastructure incidents and operational procedures.

> **Repository Scope Note:** While the project evaluation probes all of the domains above, the PDF source documents currently present in `01_Domain_Documents/` cover **Amazon EC2, Amazon RDS, Amazon S3, and Ubuntu Server** (`01_Domain_Documents/Jenkins/`, `01_Domain_Documents/Kubernetes/`, and `01_Domain_Documents/Monitoring/` exist as empty placeholder directories).

### End-to-End Pipeline Stages

1. **Domain-Specific Document Collection (`01_Domain_Documents/`):** Curate authoritative vendor PDFs (AWS EC2, RDS, S3 User Guides and Ubuntu Server Guide) to ground domain adaptation in primary technical documentation.
2. **PDF Processing and Text Extraction (`scripts/extract_pdfs.py`):** Convert raw PDFs page by page into plain text with explicit `===== PAGE <N> =====` traceability markers.
3. **Corpus Cleaning and Preprocessing (`scripts/clean_corpus.py`):** Normalize ligatures/whitespace, strip repeated headers, copyright notices, standalone page numbers, short pages (`< 100` characters), and dot-leader table-of-contents pages into `02_Preprocessed_Data/cleaned_corpus_v2.txt`.
4. **Continual Pre-Training Dataset Preparation (`scripts/prepare_mlx_cpt_data_v3_2_8.py`, `scripts/build_cpt_dataset_v3_2_9.py`):** Sanitize credentials/keys, tokenize with the local Qwen2.5-7B tokenizer, group into non-overlapping chunks (`<= 500` content tokens, `>= 80` minimum), split deterministically by 10-page groups (`train`/`valid`), audit security and hashes, and exclude 88 human-approved TOC-only chunks to produce `04_Continual_Pretraining/mlx_data_7b_v3_2_9/`.
5. **Continual Pre-Training Experiments (`04_Continual_Pretraining/`):** Run a 10-iteration MLX-LM LoRA smoke test (`cpt_7b_v3_2_9_smoke`) followed by a 200-iteration CPT continuation (`cpt_7b_v3_2_9_run1`), selecting the iteration 50 adapter (`04_Continual_Pretraining/evaluation/cpt_iter50/`) based on lowest validation loss.
6. **Instruction-Response Dataset Creation (`scripts/prepare_dataset_sources.py`, `scripts/generate_dataset.py`):** Select keyword-rich documentation pages into `source_material.txt` and generate 50 source-grounded `instruction`/`output` pairs via local Ollama inference.
7. **Dataset Validation and Manual Review (`scripts/validate_dataset.py`, `scripts/merge_reviewed_dataset.py`):** Run automated length, sentence-count, schema, deduplication, and template-diversity checks (`06_Model_Evaluation/dataset_quality_report.txt`), manually review and correct a 15-record sample (`06_Model_Evaluation/manual_review_results.csv`), and merge corrections back into `03_Instruction_Dataset/instruction_dataset.jsonl`.
8. **LoRA-Based Instruction Fine-Tuning (`05_Instruction_Finetuning/`):** Format the 50 instruction records into `### Instruction:` / `### Response:` prompt completions (`41` train / `9` valid) and run 40 iterations of MLX-LM LoRA fine-tuning initialized from the CPT iteration 50 adapter (`05_Instruction_Finetuning/checkpoints/instruction_lora_v1/`).
9. **Model Evaluation (`06_Model_Evaluation/final_outputs/`):** Generate qualitative troubleshooting responses across five infrastructure scenarios (EC2, Linux disk, Kubernetes pod, Jenkins pipeline, monitoring alert).
10. **Base vs. CPT vs. Instruction-Tuned Comparison:** Compare all three model configurations side by side across the 15 generated output files to assess domain terminology, factual accuracy, conciseness, and failure modes.

### Pipeline Architecture

```mermaid
flowchart TD
    A["PDF Documentation (01_Domain_Documents)"] --> B["PDF Extraction (scripts/extract_pdfs.py)"]
    B --> C["Text Cleaning and Preprocessing (scripts/clean_corpus.py)"]
    C --> D["Domain-Specific Corpus (cleaned_corpus_v2.txt)"]
    D --> E["Sanitization, Tokenization, Chunking & Audits (v3.2.8 to v3.2.9)"]
    E --> F["Continual Pre-Training (MLX-LM LoRA: smoke + 200 iters)"]
    F --> G["CPT Adapter (evaluation/cpt_iter50)"]
    B --> H["Instruction Dataset Preparation (Ollama Qwen2.5-7B + Validation + Review)"]
    G --> I["LoRA Instruction Fine-Tuning (41 train / 9 valid, 40 iters)"]
    H --> I
    I --> J["Final Instruction-Tuned Adapter (instruction_lora_v1)"]
    J --> K["Inference and Evaluation (06_Model_Evaluation/final_outputs)"]
```

### Model Adaptation Progression

```mermaid
flowchart LR
    B["Base Model (Qwen2.5-7B 4-bit)"] --> C["CPT Adaptation (cpt_iter50 LoRA Adapter)"]
    C --> I["Instruction Fine-Tuning (instruction_lora_v1)"]
    I --> F["Final Domain-Specific Assistant (IT Troubleshooting Prototype)"]
```

---

## 2. Project Objectives

- Develop a domain-specific troubleshooting assistant grounded in technical infrastructure documentation.
- Adapt a pre-trained open-weights language model to AWS and Linux infrastructure terminology and operational concepts.
- Prepare a clean, auditable, security-sanitized technical corpus from official AWS and Ubuntu Server PDF documentation.
- Perform continual pre-training (CPT) on domain-specific text using parameter-efficient LoRA adapters.
- Construct a structured, source-traceable instruction-response dataset covering factual, procedural, and comparative questions.
- Perform LoRA-based instruction fine-tuning initialized from the selected CPT adapter state.
- Systematically compare the **base model**, **CPT-adapted model**, and **instruction-tuned model** on representative incident-troubleshooting prompts.
- Evaluate the usefulness, conciseness, factual accuracy, and limitations of generated troubleshooting responses.
- Demonstrate that a complete end-to-end LLM adaptation pipeline—data preparation, CPT, SFT, and evaluation—can be executed locally on Apple Silicon hardware without cloud GPUs.

> **Scope Boundary:** This work is a local experimental prototype demonstrating the adaptation pipeline. It does **not** achieve production-grade reliability and does **not** replace experienced systems, cloud, or DevOps engineers.

---

## 3. Hardware and Software Environment

All local training, tokenization, auditing, and inference in the active pipeline run on Apple Silicon via Apple's **MLX** and **MLX-LM** frameworks using unified memory—**not** NVIDIA CUDA or `bitsandbytes`.

### Hardware Environment

| Component | Specification |
|---|---|
| Device | MacBook Air |
| Processor | Apple M2 |
| CPU | 8 cores (4 performance + 4 efficiency cores) |
| Unified Memory | 16 GB |
| Architecture | Apple Silicon / ARM64 |

### Software Environment (Verified in `.venv`)

| Package / Runtime | Verified Version | Purpose |
|---|---:|---|
| Python | `3.12.7` | Core runtime (`.python-version`: `3.12`) |
| `uv` | Project package manager | Virtual environment (`.venv`) and dependency lock (`uv.lock`) |
| `mlx` | `0.32.5` | Apple Silicon array/tensor framework |
| `mlx-lm` | `0.32.2` | LoRA training, evaluation, and text generation (`mlx-lm[train]>=0.32.2`) |
| `torch` | `2.15.0` | Early MPS compatibility tests (`test_model.py`, `train_smoke_test.py`) |
| `transformers` | `5.27.1` | Local Qwen2.5 tokenizer loading and early PyTorch experiments |
| `datasets` | `5.2.0` | Hugging Face dataset utilities |
| `accelerate` | `1.16.0` | PyTorch training/device utilities |
| `peft` | `0.22.0` | LoRA ecosystem dependency |
| `pypdf` | `7.4.0` | Page-by-page PDF text extraction (`extract_pdfs.py`) |
| `requests` | `2.34.2` | Local Ollama HTTP API calls (`generate_dataset.py`) |
| `numpy` | `2.5.5` | Token array serialization (early `prepare_tokens.py`) |

> **Reproducibility Note on `python-dotenv`:** `scripts/generate_dataset.py` executes `from dotenv import load_dotenv`, but `python-dotenv` is **not** declared in `pyproject.toml` and is **not** installed in the current `.venv`. See [Section 12](#12-installation-and-environment-setup) for installation guidance.

### Base Model Selection: Why Qwen2.5-7B 4-bit Replaced Qwen2.5-1.5B

Early exploratory files in the repository (`04_Continual_Pretraining/config.py`, `04_Continual_Pretraining/test_model.py`, `04_Continual_Pretraining/quantized_model/`, and `04_Continual_Pretraining/checkpoints/cpt_smoke/`) targeted **Qwen2.5-1.5B** (`hidden_size: 1536`, `num_attention_heads: 12`). Because the smaller 1.5B model exhibited repetitive and unstable generation behavior in testing, the active pipeline transitioned to the **4-bit quantized Qwen2.5-7B model**:

- **Local Model Directory:** `04_Continual_Pretraining/qwen2.5-7b-4bit`
- **Source Model:** `mlx-community/Qwen2.5-7B-4bit` (converted from `Qwen/Qwen2.5-7B`)
- **Architecture Parameters (`config.json`):** `Qwen2ForCausalLM`, 28 hidden layers, `hidden_size = 3584`, `intermediate_size = 18944`, 28 attention heads, 4 KV heads, `vocab_size = 152064`, 4-bit group-size 64 quantization.

Using MLX and MLX-LM with 4-bit quantization and gradient checkpointing allowed 7B-parameter LoRA training and inference to fit within the MacBook Air's 16 GB unified memory budget.

---

## 4. Dataset and Documentation Sources

### Source Documents and Verified Corpus Statistics

Raw PDF manuals reside in `01_Domain_Documents/`, are extracted page by page into `02_Preprocessed_Data/extracted_text/`, and are cleaned by `scripts/clean_corpus.py` into `02_Preprocessed_Data/cleaned_corpus_v2.txt`.

Per `02_Preprocessed_Data/corpus_cleaning_report_v2.txt` (and verified by `04_Continual_Pretraining/mlx_data_7b_v3_2_8/report.json`):

| Document | Source Path | Retained Pages | Skipped Pages | Retained Words |
|---|---|---:|---:|---:|
| AWS EC2 User Guide | `01_Domain_Documents/AWS/AWS_EC2_User_Guide.pdf` | 4,226 | 3 | 841,028 |
| AWS RDS User Guide | `01_Domain_Documents/AWS/AWS_RDS_User_Guide.pdf` | 6,633 | 25 | 1,319,676 |
| AWS S3 User Guide | `01_Domain_Documents/AWS/AWS_S3_User_Guide.pdf` | 4,049 | 2 | 927,303 |
| Ubuntu Server Guide | `01_Domain_Documents/Linux/Ubuntu_Server_Guide.pdf` | 1,212 | 9 | 306,275 |
| **Total** | **4 PDF manuals** | **16,120** | **39** | **3,394,282** |

*(Output corpus size: `23,780,084` bytes / characters in `cleaned_corpus_v2.txt`; earlier v1 `cleaned_corpus.txt` retained 16,138 pages and 3,487,091 words.)*

### Corpus Preparation Rationale and Extraction Limitations

- **Why domain-specific documentation is necessary:** General-purpose LLMs often confuse cloud-provider CLI flags, Linux service paths, and product-specific diagnostics. Official manuals supply exact service semantics, status-check definitions, and configuration constraints.
- **PDF-to-text conversion (`scripts/extract_pdfs.py`):** Uses `pypdf.PdfReader` to extract each PDF page sequentially and inserts explicit `===== PAGE <N> =====` delimiters so downstream datasets can trace every chunk or Q&A record back to its exact document and page number.
- **Text cleaning (`scripts/clean_corpus.py`):**
  - Replaces PDF ligatures (`ﬀ`, `ﬁ`, `ﬂ`, `ﬃ`, `ﬄ`, `ﬅ`, `ﬆ`), non-breaking spaces, zero-width spaces, and soft hyphens.
  - Collapses repeated spaces/tabs and excessive blank lines.
  - Strips lines matching `Copyright ©`, repeated `Amazon ... User Guide` headers, and standalone Arabic/Roman page numbers.
  - Drops pages with `< 100` characters after cleaning and pages identified as dot-leader Tables of Contents (`Table of Contents` + `>= 4` dot-leader lines).
  - Emits `===== SOURCE: <filename> =====` and `--- PAGE <N> ---` markers.
- **Source traceability:** Retaining source document names and page numbers enables later audits, provenance manifests, and manual fact-checking against original PDF pages.
- **Observed extraction limitations:** PDF text extraction is inherently imperfect. Visual inspection and quality audits documented **merged multi-column/table cells, fragmented lines, concatenated words, and malformed or truncated JSON/CLI examples** across page boundaries. The cleaned corpus is *not* free of extraction noise.

---

## 5. Continual Pre-Training Dataset

### Final CPT Dataset (`04_Continual_Pretraining/mlx_data_7b_v3_2_9/`)

The final CPT dataset was produced in two audited stages: `v3.2.8` (`scripts/prepare_mlx_cpt_data_v3_2_8.py`) followed by `v3.2.9` (`scripts/build_cpt_dataset_v3_2_9.py`).

| Metric | `v3.2.8` Baseline | `v3.2.9` Final (Used for CPT) |
|---|---:|---:|
| Training chunks | 15,799 | **15,711** |
| Validation chunks | 871 | **871** |
| **Total chunks** | **16,670** | **16,582** |
| Training tokens | 5,507,908 | **5,465,808** |
| Validation tokens | 311,506 | **311,506** |
| Excluded TOC-only chunks | — | **88** (all from `train`) |
| Chunk token bounds | 80 – 500 content tokens | 80 – 500 content tokens |
| Training `max_seq_length` | 512 tokens | **512 tokens** |

#### Source Breakdown in `v3.2.9` (`source_manifest.jsonl`)

| Source Document | Train Chunks | Valid Chunks | Total Chunks | Excluded in `v3.2.9` |
|---|---:|---:|---:|---:|
| `AWS_EC2_User_Guide.txt` | 4,280 | 231 | 4,511 | 21 |
| `AWS_RDS_User_Guide.txt` | 6,224 | 343 | 6,567 | 43 |
| `AWS_S3_User_Guide.txt` | 3,881 | 193 | 4,074 | 24 |
| `Ubuntu_Server_Guide.txt` | 1,326 | 104 | 1,430 | 0 |
| **Total** | **15,711** | **871** | **16,582** | **88** |

### How the CPT Dataset Was Constructed

1. **Whole-Corpus Security Sanitization (`v3.2.8`):** Before chunking, `prepare_mlx_cpt_data_v3_2_8.py` preserves `===== SOURCE: ... =====` and `--- PAGE N ---` markers while redacting/removing:
   - SSH host-key bundles (`2` removed) and standalone PEM private-key blocks (`1` removed).
   - Inline/PDF-wrapped `PRIVATE KEY` markers (`6` inline + `4` wrapped replaced).
   - Complete OpenSSL RSA private-key dumps (via a bounded state parser; `0` complete dumps removed).
   - AWS access key IDs (`49` redacted), URL credentials (`2` redacted), secret/password assignments (`175` redacted), and cloud-init/installer temporary password disclosures (`6` total redactions across prose/log patterns).
2. **Tokenization and Paragraph/Code-Aware Chunking:**
   - Uses the local Qwen2.5-7B tokenizer (`04_Continual_Pretraining/qwen2.5-7b-4bit`).
   - Splits each page into paragraph and fenced-code units, discarding standalone Amazon trademark disclaimers (`3` discarded) and chunks under `80` tokens (`831` discarded in `v3.2.8`).
   - Packs units up to `CHUNK_SIZE = 500` content tokens per JSONL `{"text": ...}` record without cross-chunk overlap. During MLX-LM training, `max_seq_length` is set to `512` tokens so complete chunks fit within a fixed context window.
   - **Why fixed/bounded chunks are used:** Bounded chunk lengths prevent out-of-memory spikes on 16 GB unified memory and standardize sequence padding/batching during causal language modeling.
3. **Deterministic Group-Based Train/Validation Split (Leakage Prevention):**
   - Pages are grouped in contiguous blocks of `PAGE_GROUP_SIZE = 10` pages per source (`<source>:<page // 10>`).
   - Each 10-page group is hashed with SHA-256 and assigned to `valid` when `int(digest[:16], 16) % 20 == 0` (~5.35% of tokens in `v3.2.8`), ensuring **zero group overlap** (`overlapping_groups = 0`) between `train` and `valid` so adjacent paragraphs from the same topic cannot leak across splits.
   - Keeping validation data strictly separate is essential to detect overfitting rather than memorization of neighboring text.
4. **Human-Approved TOC Exclusion (`v3.2.9`):**
   - `scripts/verify_toc_candidates_v3_2_9.py` identified 88 residual table-of-contents/index chunks containing dense dot-leader page references (`>= 5` matches of `\.{8,}\s*\d{1,5}`).
   - After explicit approval recorded in `04_Continual_Pretraining/toc_exclusion_approvals.csv`, `scripts/build_cpt_dataset_v3_2_9.py` removed those **88** records from `train.jsonl` (leaving `valid.jsonl` untouched at 871 records) without rewriting any remaining text, and verified SHA-256 integrity (`integrity_audit.json`: `"passed": true`).
5. **Preserved Artifacts and Remaining Limitations:**
   - The original corpus (`cleaned_corpus_v2.txt`) and earlier dataset versions (`mlx_data`, `mlx_data_7b`, `mlx_data_7b_v2`, `mlx_data_7b_v3` through `mlx_data_7b_v3_2_8`) are preserved as immutable provenance artifacts.
   - `scripts/final_audit_and_sample_v3_2_9.py` generated a 50-record stratified manual-review sample (`40` train + `10` valid, seed `20261217`) and audited hashes/duplicates. Extraction noise, table formatting artifacts, and near-duplicate boilerplate across manuals are **not** completely eliminated.

---

## 6. Continual Pre-Training Implementation

Continual Pre-Training (CPT) performs unsupervised next-token prediction over raw domain text before instruction fine-tuning. Its goal is to adapt the model's internal representations to domain vocabulary, CLI patterns, AWS resource semantics, and Linux administrative phrasing prior to teaching instruction-following format.

Using `mlx_lm.lora` on the local 4-bit Qwen2.5-7B model (`04_Continual_Pretraining/qwen2.5-7b-4bit`) and dataset `04_Continual_Pretraining/mlx_data_7b_v3_2_9/`, two training runs were executed:

### 1. CPT Smoke Test (`04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_smoke/`)

Verified end-to-end MLX-LM LoRA training, checkpoint saving, and adapter inference on Apple Silicon before committing to a longer run.

- **Iterations:** `10` (`save_every: 5`, `steps_per_eval: 5`, `steps_per_report: 1`, `val_batches: 2`).
- **Saved Checkpoints:** `0000005_adapters.safetensors`, `0000010_adapters.safetensors`, and `adapters.safetensors`.
- **Outcome:** Pipeline execution, adapter loading, and inference completed without memory errors.

### 2. Main CPT Continuation (`04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_run1/`)

Continued training from the smoke-test adapter (`resume_adapter_file`: `04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_smoke/0000010_adapters.safetensors`) for `200` additional iterations.

#### Shared MLX-LM LoRA Configuration (`adapter_config.json`)

| Hyperparameter | Value |
|---|---|
| Base Model | `04_Continual_Pretraining/qwen2.5-7b-4bit` |
| Dataset | `04_Continual_Pretraining/mlx_data_7b_v3_2_9` |
| Fine-Tune Type | `lora` |
| LoRA Rank / Scale / Dropout | `rank = 8`, `scale = 20.0`, `dropout = 0.0` |
| Target Layers (`num_layers`) | `16` |
| Batch Size / Grad Accumulation | `batch_size = 1`, `grad_accumulation_steps = 1` |
| Learning Rate / Optimizer | `1e-5`, `adam` |
| Max Sequence Length | `512` |
| Gradient Checkpointing | `true` |
| Checkpoints Saved (`run1`) | Iterations `50`, `100`, `150`, `200` (`save_every: 50`) |
| Validation Batches (`val_batches`) | `2` |

#### Observed CPT Validation Loss (`cpt_7b_v3_2_9_run1`)

| Stage | Validation Loss | Checkpoint Status |
|---|---:|---|
| Start | `1.206` | Resumed from smoke iter 10 |
| **Iteration 50** | **`0.830`** | **Selected candidate (`evaluation/cpt_iter50/`)** |
| Iteration 100 | `1.594` | Saved (`0000100_adapters.safetensors`) |
| Iteration 150 | `1.692` | Saved (`0000150_adapters.safetensors`) |
| Iteration 200 | `1.750` | Saved (`0000200_adapters.safetensors` / `evaluation/cpt_iter200/`) |

*(Note: Raw stdout training logs from `mlx_lm.lora` are not stored as files in the repository; the validation loss values above are documented from the experiment record, while all checkpoint files and `adapter_config.json` manifests are verified on disk. SHA-256 checksums confirm `04_Continual_Pretraining/evaluation/cpt_iter50/adapters.safetensors` is an exact copy of `cpt_7b_v3_2_9_run1/0000050_adapters.safetensors`, and `evaluation/cpt_iter200/adapters.safetensors` matches `0000200_adapters.safetensors`.)*

### Adapter Selection & Statistical Qualification

- **Selection Rationale:** Validation loss dropped from `1.206` at start to `0.830` at iteration 50, then rose sharply at iterations 100 (`1.594`), 150 (`1.692`), and 200 (`1.750`), suggesting overfitting or optimization instability beyond iteration 50 under `batch_size = 1`. Therefore, the **iteration 50 adapter** was selected as the CPT candidate for downstream instruction fine-tuning.
- **Important Qualification:** CPT validation used **`val_batches = 2`** (only 2 single-example batches out of 871 validation chunks). These validation loss measurements are **preliminary and not statistically conclusive**, and they **do not** prove that CPT improved downstream factual accuracy.

---

## 7. Instruction Dataset Preparation

**Dataset File:** `03_Instruction_Dataset/instruction_dataset.jsonl` (`50` records)

### Generation Workflow

1. **Source Selection (`scripts/prepare_dataset_sources.py`):** Scans `02_Preprocessed_Data/extracted_text/` pages (`>= 100` words) against 20 infrastructure keywords (`security group`, `instance`, `ebs volume`, `cloudwatch`, `database`, `bucket policy`, `troubleshooting`, etc.) and selects up to 100 top-scoring pages per guide into `03_Instruction_Dataset/source_material.txt`.
2. **Synthetic Pair Generation (`scripts/generate_dataset.py`):** Queries a local Ollama server (`http://localhost:11434/api/chat`) running Qwen2.5 7B (`LLM_MODEL` via `.env`, `temperature = 0.2`, `num_ctx = 8192`) using `03_Instruction_Dataset/dataset_generation_prompt.md` rules: minimum 30-word answers (targeting 40–60 words, 1–3 sentences), non-verbatim paraphrasing, JSON schema enforcement, and deterministic page indexing.
3. **Automated Structural Validation (`scripts/validate_dataset.py`):** Verifies 50 records, non-empty `instruction`/`output`/`source_document`/`source_page`, allowed categories, `>= 30` words, `1–3` sentences, no duplicate normalized questions/outputs, and `< 20%` repeated 4-word openings. Outputs `06_Model_Evaluation/dataset_quality_report.txt` (`No automated validation issues found.`) and a 15-record random sample (`seed = 42`) to `06_Model_Evaluation/manual_review_sample.jsonl`.
4. **Partial Manual Review & Merge (`scripts/merge_reviewed_dataset.py`):** The 15 sampled records were manually evaluated against source pages in `06_Model_Evaluation/manual_review_results.csv` (`question_relevant`, `answer_accurate`, `technically_correct`, `source_verified`, `review_comments`), corrected in `06_Model_Evaluation/manual_review_sample_corrected.jsonl`, and merged back into `03_Instruction_Dataset/instruction_dataset.jsonl` (backing up the pre-merge file to `03_Instruction_Dataset/instruction_dataset_backup.jsonl`).

### Record Schema and Metadata

Each line in `03_Instruction_Dataset/instruction_dataset.jsonl` contains six JSON fields:

| Field | Description |
|---|---|
| `instruction` | Technical question posed to the assistant |
| `input` | Optional additional context (empty string `""` in generated pairs) |
| `output` | Concise 1–3 sentence technical answer (`>= 30` words) |
| `category` | Question type: `factual`, `procedural`, or `comparative` |
| `source_document` | Origin extracted text filename for auditability |
| `source_page` | Exact PDF page number supporting the answer |

Retaining `source_document` and `source_page` preserves provenance so any reviewer can verify answers directly against the original vendor documentation.

### Category Distribution and Discrepancy Disclosure

| Category | Purpose | Prompt Target (`generate_dataset.py`) | Verified Actual (`instruction_dataset.jsonl`) |
|---|---|---:|---:|
| **Factual** | Assesses technical knowledge, concepts, components, and configuration behavior | 20 | **21** |
| **Procedural** | Requires step-by-step commands, configuration steps, or troubleshooting actions | 15 | **17** |
| **Comparative** | Distinguishes between technologies, mechanisms, prerequisites, or trade-offs | 15 | **12** |
| **Total** | | **50** | **50** |

> **Verified Coverage & Verification Caveats:**
> 1. **Single-Document Origin:** Because `scripts/generate_dataset.py` iterated sequentially from `source_index = 0` (`pages[source_index % len(pages)]`) over `source_material.txt` (which listed up to 100 EC2 pages first), **all 50 records in `03_Instruction_Dataset/instruction_dataset.jsonl` currently come from `AWS_EC2_User_Guide.txt`** (verified directly on the file). RDS, S3, and Ubuntu pages in `source_material.txt` were not reached within the 50-record cap.
> 2. **Partial Verification:** Only the **15 sampled records** in `06_Model_Evaluation/manual_review_results.csv` have documented manual verification against source pages; the remaining **35 of 50 records** have passed automated structural checks only and have **not** been independently verified in the repository.

---

## 8. Instruction Fine-Tuning Dataset Preparation

**Script:** `05_Instruction_Finetuning/scripts/prepare_instruction_data.py`  
**Output Directory:** `05_Instruction_Finetuning/mlx_instruction_data_v1/`

The preparation script converts `03_Instruction_Dataset/instruction_dataset.jsonl` into MLX-LM text completion format using a deterministic category-stratified split (`SEED = 20261218`, `VALIDATION_RATIO = 0.20` with `round(len(items) * 0.20)` per category):

| Split File | Records | Purpose |
|---|---:|---|
| `train.jsonl` | **41** | Instruction fine-tuning training split |
| `valid.jsonl` | **9** | Validation loss tracking during fine-tuning |
| `source_manifest.jsonl` | **50** | Preserves `split`, `category`, `source_document`, `source_page`, and `instruction` provenance |

*(Note: This is an actual **41 / 9** split—not 40 / 10—because `round()` per category yielded `round(21 * 0.2) = 4` factual, `round(17 * 0.2) = 3` procedural, and `round(12 * 0.2) = 2` comparative validation records, totaling `9` validation and `41` training records.)*

### Prompt Formatting

Each record in `train.jsonl` and `valid.jsonl` is stored as `{"text": ...}` formatted without a system prompt:

```text
### Instruction:
<instruction>

### Response:
<output>
```

*(If `input` is non-empty, `### Input:\n<input>\n\n` is inserted between Instruction and Response; in the current 50 records, `input` is empty.)*

- **Why train/valid splitting is required:** Holding out 9 category-stratified records allows monitoring whether LoRA fine-tuning improves loss on unseen instructions rather than merely memorizing the 41 training examples.
- **Why `source_manifest.jsonl` is retained:** MLX-LM consumes only `{"text": ...}` lines; the separate manifest retains full source-page provenance without polluting training text.
- **Why the dataset is intentionally small:** Generating, validating, and manually auditing 50 high-precision records demonstrates the full SFT pipeline within assignment scope and local hardware constraints.

> **Earlier Alternative Prep Directory (`05_QLoRA_Finetuning/`):** The repository also contains an earlier script `05_QLoRA_Finetuning/prepare_instruction_data.py` that produced chat-formatted `{"messages": [...]}` files (`38` train / `6` valid / `6` test) under `05_QLoRA_Finetuning/data/`. No training runs or checkpoints exist under `05_QLoRA_Finetuning/`.

---

## 9. LoRA-Based Instruction Fine-Tuning

**Output / Checkpoint Directory:** `05_Instruction_Finetuning/checkpoints/instruction_lora_v1/`

The instruction-tuning stage adapts the CPT-pretrained model to answer infrastructure troubleshooting questions in the `### Instruction:` / `### Response:` format. Technically, this uses **MLX-LM quantized-model LoRA fine-tuning (QLoRA-style fine-tuning on a 4-bit quantized base model)**—**not** `bitsandbytes` QLoRA.

### Verified Training Configuration (`adapter_config.json`)

| Parameter | Verified Value |
|---|---|
| Base Model | `04_Continual_Pretraining/qwen2.5-7b-4bit` |
| Adapter Initialization (`resume_adapter_file`) | `04_Continual_Pretraining/evaluation/cpt_iter50/adapters.safetensors` |
| Dataset Directory | `05_Instruction_Finetuning/mlx_instruction_data_v1` (`41` train / `9` valid) |
| Fine-Tune Method | MLX-LM `lora` |
| LoRA Rank / Scale / Dropout | `rank = 8`, `scale = 20.0`, `dropout = 0.0` |
| Target Layers (`num_layers`) | `16` |
| Batch Size / Grad Accumulation | `batch_size = 1`, `grad_accumulation_steps = 1` |
| Learning Rate / Optimizer | `1e-5`, `adam` |
| Max Sequence Length | `512` |
| Gradient Checkpointing | `true` |
| Prompt Loss Masking (`mask_prompt`) | `false` |
| Training Iterations (`iters`) | `40` |
| Evaluation Interval (`steps_per_eval`) | `10` (`val_batches = -1`, i.e., all 9 validation records) |
| Checkpoint Interval (`save_every`) | `10` (`0000010`, `0000020`, `0000030`, `0000040`, plus `adapters.safetensors`) |

### Observed Training and Validation Loss

| Iteration | Training Loss (`steps_per_report = 5`) | Validation Loss (`steps_per_eval = 10`) |
|---:|---:|---:|
| Initial (0) | — | `2.696` |
| 5 | `2.305` | — |
| 10 | `2.238` | `2.197` |
| 15 | `2.057` | — |
| 20 | `1.903` | `2.042` |
| 25 | `1.561` | — |
| 30 | `1.797` | `2.001` |
| 35 | `1.937` | — |
| **40** | `1.775` | **`1.967`** |

Validation loss decreased monotonically from **`2.696` to `1.967`** across the 40-iteration run. Because `instruction_lora_v1` was initialized from `cpt_iter50/adapters.safetensors` and continued updating those LoRA weights, **at inference time you only need to load `05_Instruction_Finetuning/checkpoints/instruction_lora_v1`**—do **not** separately stack the CPT adapter on top of it.

---

## 10. Model Evaluation

**Evaluation Outputs Directory:** `06_Model_Evaluation/final_outputs/` (`15` text files = `5` scenarios × `3` model configurations)

No automated scoring script or benchmark rubric exists for model outputs in the codebase; evaluation of the generated answers was **qualitative** (while `06_Model_Evaluation/manual_review_results.csv` and `dataset_quality_report.txt` apply to the 50-record instruction dataset, not the 15 final model outputs).

### Evaluated Model Configurations

1. **Base Model (`*_base.txt`):** `04_Continual_Pretraining/qwen2.5-7b-4bit` (no adapter).
2. **CPT-Adapted Model (`*_cpt.txt`):** Base 4-bit model + `04_Continual_Pretraining/evaluation/cpt_iter50`.
3. **Final Instruction-Tuned Model (`*_instruction.txt`):** Base 4-bit model + `05_Instruction_Finetuning/checkpoints/instruction_lora_v1`.

### Evaluated Scenarios and Observed Qualitative Findings

| Scenario | Output Files | Observed Base Behavior | Observed CPT Behavior | Observed Instruction-Tuned Behavior |
|---|---|---|---|---|
| **AWS EC2** (System status check failure) | `aws_ec2_{base,cpt,instruction}.txt` | Structured numbered steps, but hallucinated non-existent CLI commands (`describe-instance-health`, `describe-instance-metadata`) and truncated mid-sentence (`To recover from the`). | Listed step-by-step CLI checks, but also hallucinated `describe-instance-health`, inaccurately claimed `describe-instance-status` returns instance logs, and truncated mid-sentence. | Concise 4-sentence summary mentioning status checks, status history, connectivity, and instance replacement, but omitted concrete AWS CLI commands. |
| **Linux Disk** (Disk space & log growth) | `linux_disk_{base,cpt,instruction}.txt` | Provided concrete commands (`du -sh /path/to/directory/*`, `tail -f /path/to/logfile`) and practical remediation options. | Provided `du -h --max-depth=1 /path/to/directory` and additionally suggested configuring log rotation. | Very concise 4-sentence response mentioning `du` by name without full command syntax or log-inspection commands. |
| **Kubernetes Pod** (`CrashLoopBackOff`) | `kubernetes_pod_{base,cpt,instruction}.txt` | Explained `CrashLoopBackOff` and provided `kubectl describe pod`, `kubectl logs`, and `kubectl get events` (truncated mid-sentence). | Provided the same three `kubectl` commands plus common causes (image errors, configuration, resource limits; truncated mid-sentence). | Concise 4-sentence summary naming `kubectl describe pod` and `kubectl logs`, omitting `kubectl get events` and concrete diagnostic flags. |
| **Jenkins Pipeline** (Deployment failure) | `jenkins_pipeline_{base,cpt,instruction}.txt` | Detailed numbered checklist (Console Output, Credentials, SSH Connectivity; truncated mid-sentence). | Complete 5-step checklist covering console output, credentials, SSH connectivity, deployment scripts, and target server logs/resources. | Summarized the 5 troubleshooting steps in one short paragraph, **then emitted a trailing token degeneration artifact**: `user-guide!topic:aws-ec2-instance/!58!4!4!4!...` |
| **Monitoring Alert** (High CPU on EC2) | `monitoring_alert_{base,cpt,instruction}.txt` | 5-step list covering CloudWatch metrics, logs, instance config, profiling, and scaling (truncated at step 5). | Complete paragraph covering CloudWatch console/CLI, CPU optimization, vertical/horizontal scaling, and AWS Auto Scaling. | Very brief 3-sentence summary lacking specific CloudWatch or OS-level diagnostic commands (`top`, `mpstat`, metric names). |

### Honest Assessment of Qualitative Results

- **CPT was not consistently superior:** In some scenarios (e.g., Linux log rotation, Jenkins completeness, Monitoring Auto Scaling), CPT produced complete, relevant responses; in AWS EC2, however, both Base and CPT hallucinated non-existent AWS CLI subcommands (`describe-instance-health`), and CPT introduced a factual inaccuracy about `describe-instance-status` returning logs.
- **Base model often gave richer command detail:** On Linux disk and EC2, the base model provided concrete command templates that the instruction-tuned model compressed away.
- **Instruction-tuned responses became overly concise and showed out-of-distribution leakage:** Because `instruction_lora_v1` was trained with `mask_prompt = false` on only 41 short (~40–55 word) EC2-only answers, it learned the compact 3–4 sentence style (which lowered validation loss from `2.696` to `1.967`), but stripped out useful CLI commands and leaked an AWS EC2 metadata/repetition artifact at the end of `jenkins_pipeline_instruction.txt`.
- **Token-limit truncation:** Six of the base and CPT outputs (`aws_ec2_{base,cpt}`, `kubernetes_pod_{base,cpt}`, `jenkins_pipeline_base`, `monitoring_alert_base`) stop mid-sentence due to the generation token cap used during evaluation.
- **Validation loss != real-world quality:** Lower instruction validation loss reflects adaptation to the target distribution and format, not proven improvement in real-world troubleshooting accuracy.

---

## 11. Project Directory Structure

*(Excludes `.venv/`, `.git/`, `__pycache__/`, `.DS_Store`, Hugging Face `.cache/`, and individual large `.safetensors` binary weight files inside checkpoint/model directories.)*

```text
Assignment_1A/
├── .env.example                                   # Template environment file (LLM_MODEL=qwen2.5:7b)
├── .gitignore                                     # Excludes .venv, .env, base model weights & intermediate caches
├── .python-version                                # Python 3.12 pin
├── README.md                                      # Project documentation (this file)
├── end_to_end_pipeline.ipynb                      # Reproducible stage-by-stage Jupyter notebook
├── pyproject.toml                                 # Project metadata & dependencies (uv)
├── uv.lock                                        # Locked dependency graph
├── src/
│   └── assignment_1a/
│       └── __init__.py                            # Minimal package entrypoint
├── 01_Domain_Documents/
│   ├── AWS/
│   │   ├── AWS_EC2_User_Guide.pdf                 # Source PDF (4,226 retained pages)
│   │   ├── AWS_RDS_User_Guide.pdf                 # Source PDF (6,633 retained pages)
│   │   └── AWS_S3_User_Guide.pdf                  # Source PDF (4,049 retained pages)
│   ├── Linux/
│   │   └── Ubuntu_Server_Guide.pdf                # Source PDF (1,212 retained pages)
│   ├── Jenkins/                                   # Empty placeholder directory
│   ├── Kubernetes/                                # Empty placeholder directory
│   └── Monitoring/                                # Empty placeholder directory
├── 02_Preprocessed_Data/
│   ├── extracted_text/
│   │   ├── AWS/                                   # Extracted .txt files (EC2, RDS, S3)
│   │   ├── Linux/                                 # Extracted .txt file (Ubuntu Server Guide)
│   │   ├── Jenkins/                               # Empty
│   │   ├── Kubernetes/                            # Empty
│   │   └── Monitoring/                            # Empty
│   ├── cleaned_corpus.txt                         # v1 cleaned corpus (16,138 pages, preserved)
│   ├── corpus_cleaning_report.txt                 # v1 cleaning summary
│   ├── cleaned_corpus_v2.txt                      # Active cleaned corpus (16,120 pages, 3,394,282 words)
│   └── corpus_cleaning_report_v2.txt              # Active cleaning report
├── 03_Instruction_Dataset/
│   ├── dataset_generation_prompt.md               # Prompt specification for 50 instruction pairs
│   ├── source_material.txt                        # Keyword-filtered source pages for generation
│   ├── instruction_dataset.jsonl                  # Active 50-record instruction dataset (post-merge)
│   └── instruction_dataset_backup.jsonl           # Pre-merge backup created by merge_reviewed_dataset.py
├── 04_Continual_Pretraining/
│   ├── config.py                                  # Legacy PyTorch/MPS 1.5B smoke-test config
│   ├── mlx_pretrain_config.yaml                   # Early MLX-LM 1.5B config
│   ├── prepare_tokens.py                          # Legacy NumPy tokenizer script (1.5B)
│   ├── prepare_mlx_dataset.py                     # Early v1 MLX chunking script
│   ├── train_smoke_test.py                        # Legacy PyTorch/MPS 1.5B smoke test
│   ├── test_model.py                              # Legacy PyTorch/MPS 1.5B inference check
│   ├── test_cpt_v2.py                             # MLX-LM Base vs. cpt_7b_v2_smoke comparison script
│   ├── toc_exclusion_approvals_template.csv       # Template CSV for human TOC review
│   ├── toc_exclusion_approvals.csv                # Signed-off 88 TOC exclusions for v3.2.9
│   ├── quantized_model/                           # Local Qwen2.5-1.5B 4-bit model (legacy)
│   ├── qwen2.5-7b-4bit/                           # Active local Qwen2.5-7B 4-bit base model
│   ├── data/                                      # Legacy .npy tokenized arrays & report (1.5B)
│   ├── mlx_data*/                                 # Preserved CPT dataset iterations (v1 .. v3.2.8)
│   ├── mlx_data_7b_v3_2_9/                        # Active CPT dataset (15,711 train / 871 valid)
│   │   ├── train.jsonl                            # Training chunks
│   │   ├── valid.jsonl                            # Validation chunks
│   │   ├── source_manifest.jsonl                  # Per-chunk provenance + SHA-256 hashes
│   │   ├── exclusion_manifest.jsonl               # Log of 88 excluded TOC chunks
│   │   ├── comparison_report.json                 # v3.2.8 -> v3.2.9 diff & integrity summary
│   │   ├── integrity_audit.json                   # Passed integrity check report
│   │   ├── manual_review_sample_manifest_v1.json  # 50-chunk manual review sample index
│   │   ├── manual_review_train_v1.txt             # 40 sampled train chunks for human review
│   │   ├── manual_review_valid_v1.txt             # 10 sampled valid chunks for human review
│   │   ├── security_findings_classification_v1.json # Classification of placeholder/redacted matches
│   │   ├── quality_exclusion_review_v1.jsonl      # Quality-flagged candidate review records
│   │   ├── duplicate_review_v1.txt                # Exact duplicate inspection log
│   │   └── toc_exclusion_full_review.txt          # Full text review of excluded TOC candidates
│   ├── checkpoints/
│   │   ├── cpt_smoke/                             # Legacy 1.5B smoke checkpoint
│   │   ├── pretrain_adapter/                      # Legacy 1.5B CPT checkpoint
│   │   ├── cpt_7b_smoke/                          # Early 7B smoke checkpoint
│   │   ├── cpt_7b_v2_smoke/                       # Early 7B v2 smoke checkpoint
│   │   ├── cpt_7b_v3_2_9_smoke/                   # Active v3.2.9 10-iter smoke adapters (5, 10)
│   │   └── cpt_7b_v3_2_9_run1/                    # Active v3.2.9 200-iter CPT adapters (50..200)
│   └── evaluation/
│       ├── cpt_iter50/                            # Selected CPT adapter (copied from iter 50)
│       └── cpt_iter200/                           # Comparison CPT adapter (copied from iter 200)
├── 05_Instruction_Finetuning/
│   ├── scripts/
│   │   └── prepare_instruction_data.py            # Formats & splits 50 records -> 41 train / 9 valid
│   ├── mlx_instruction_data_v1/
│   │   ├── train.jsonl                            # 41 instruction-formatted training records
│   │   ├── valid.jsonl                            # 9 instruction-formatted validation records
│   │   └── source_manifest.jsonl                  # 50-record split & provenance manifest
│   └── checkpoints/
│       └── instruction_lora_v1/                   # Final LoRA checkpoints (10, 20, 30, 40) + config
├── 05_QLoRA_Finetuning/                           # Earlier chat-format SFT prep (unused for training)
│   ├── prepare_instruction_data.py                # Chat-messages formatter (38 train / 6 valid / 6 test)
│   └── data/                                      # train.jsonl, valid.jsonl, test.jsonl
├── 06_Model_Evaluation/
│   ├── dataset_quality_report.txt                 # Automated validation report for instruction_dataset.jsonl
│   ├── manual_review_sample.jsonl                 # 15 sampled instruction records (seed 42)
│   ├── manual_review_sample_corrected.jsonl       # Manually corrected 15 instruction records
│   ├── manual_review_results.csv                  # Per-record human review rubric for the 15 samples
│   └── final_outputs/                             # 15 qualitative comparison outputs (5 scenarios x 3 models)
├── 07_Assignment_Report/                          # Empty directory reserved for report deliverables
└── scripts/
    ├── extract_pdfs.py                            # Stage 2: PDF -> extracted_text/*.txt
    ├── clean_corpus.py                            # Stage 3: extracted_text -> cleaned_corpus_v2.txt
    ├── audit_corpus_language.py                   # Checks corpus/v2 for non-English scripts
    ├── prepare_mlx_cpt_data_v3_2_6.py             # Historical CPT prep v3.2.6
    ├── prepare_mlx_cpt_data_v3_2_7.py             # Historical CPT prep v3.2.7
    ├── inspect_v3_2_7_password_matches.py         # Interactive utility to locate literal passwords
    ├── prepare_mlx_cpt_data_v3_2_8.py             # Stage 4a: Sanitized CPT chunking & audits (v3.2.8)
    ├── audit_cpt_dataset_v3_2_8.py                # Integrity audit & 30-record sampler for v3.2.8
    ├── inspect_cpt_quality_candidates.py          # Summarizes flagged quality candidates in v3.2.8
    ├── audit_toc_chunks_v3_2_9.py                 # Scans v3.2.8 for dot-leader TOC candidates
    ├── verify_toc_candidates_v3_2_9.py            # Exports >=5-match TOC candidates for review
    ├── audit_cpt_quality_v3_2_9.py                # Scans v3.2.8 for Base64/hex/table/UI noise flags
    ├── build_cpt_dataset_v3_2_9.py                # Stage 4b: Applies 88 approved TOC exclusions -> v3.2.9
    ├── audit_cpt_v3_2_9.py                        # Read-only security, duplicate & hash audit on v3.2.9
    ├── final_audit_and_sample_v3_2_9.py           # Generates 50-record stratified manual sample on v3.2.9
    ├── prepare_dataset_sources.py                 # Stage 6a: Extracts keyword-scored pages for SFT gen
    ├── generate_dataset.py                        # Stage 6b: Generates 50 Q&A pairs via Ollama
    ├── validate_dataset.py                        # Stage 7a: Automated quality check + 15-sample export
    ├── merge_reviewed_dataset.py                  # Stage 7b: Merges 15 corrected records into dataset
    ├── download_model.py                          # Setup: Downloads mlx-community/Qwen2.5-7B-4bit locally
    ├── run_inference.py                           # Inference CLI for Base / CPT / Instruction models
    └── evaluate_models.py                         # Runs 5-scenario Base/CPT/Instruction comparison
```

### Script Inventory

#### Corpus & CPT Data Preparation Scripts

| Script | Stage | Purpose | Input | Output | When to Run |
|---|---|---|---|---|---|
| `scripts/extract_pdfs.py` | 2 (PDF Extraction) | Extracts page-delimited text from all category PDFs via `pypdf` | `01_Domain_Documents/**/*.pdf` | `02_Preprocessed_Data/extracted_text/**/*.txt` | Once after placing raw PDFs |
| `scripts/clean_corpus.py` | 3 (Cleaning) | Normalizes ligatures/whitespace, strips headers/page numbers/short & TOC pages | `02_Preprocessed_Data/extracted_text/**/*.txt` | `02_Preprocessed_Data/cleaned_corpus_v2.txt` + `corpus_cleaning_report_v2.txt` | After PDF extraction |
| `scripts/audit_corpus_language.py` | 3/4 (Audit) | Scans for Chinese, Cyrillic, Arabic, and Devanagari characters | `cleaned_corpus_v2.txt`, `mlx_data_7b_v2/{train,valid}.jsonl` | Stdout character counts & samples | Diagnostic check after cleaning |
| `scripts/prepare_mlx_cpt_data_v3_2_8.py` | 4a (CPT Prep) | Sanitizes credentials/keys, tokenizes with Qwen2.5-7B, chunks (`80–500` tokens), splits by 10-page groups, audits | `cleaned_corpus_v2.txt`, `04_Continual_Pretraining/qwen2.5-7b-4bit` | `04_Continual_Pretraining/mlx_data_7b_v3_2_8/` | After corpus cleaning |
| `scripts/audit_cpt_dataset_v3_2_8.py` | 4a (Audit) | Verifies manifest hashes/counts and creates 30-record manual sample | `mlx_data_7b_v3_2_8/` | `final_integrity_audit_v1.json`, `manual_review_samples_v1.txt` | After `v3.2.8` generation |
| `scripts/audit_toc_chunks_v3_2_9.py` | 4b (TOC Scan) | Counts dot-leader TOC candidates in `v3.2.8` | `mlx_data_7b_v3_2_8/{train,valid}.jsonl` | Stdout summary + first 30 samples | Before TOC exclusion |
| `scripts/verify_toc_candidates_v3_2_9.py` | 4b (TOC Export) | Exports chunks with `>= 5` TOC dot-leader matches for human approval | `mlx_data_7b_v3_2_8/{train,valid}.jsonl` | `mlx_data_7b_v3_2_8/toc_candidates_verified_review.txt` | To prepare `toc_exclusion_approvals.csv` |
| `scripts/audit_cpt_quality_v3_2_9.py` & `scripts/inspect_cpt_quality_candidates.py` | 4b (Quality Audit) | Flags long hex/Base64, UI prompts, tables, and word concatenations in `v3.2.8` | `mlx_data_7b_v3_2_8/` | `quality_review_candidates_v1.jsonl`, `quality_review_examples_v1.txt` | Diagnostic quality inspection |
| `scripts/build_cpt_dataset_v3_2_9.py` | 4b (CPT Final) | Applies explicit `EXCLUDE` approvals from CSV without rewriting text | `mlx_data_7b_v3_2_8/` + `toc_exclusion_approvals.csv` | `04_Continual_Pretraining/mlx_data_7b_v3_2_9/` | After approving TOC exclusions |
| `scripts/audit_cpt_v3_2_9.py` | 4b (Security Audit) | Read-only security, exact-duplicate, and manifest SHA-256 verification | `mlx_data_7b_v3_2_9/` | Stdout `AUDIT PASS` / `REVIEW REQUIRED` | Before starting CPT training |
| `scripts/final_audit_and_sample_v3_2_9.py` | 4b (Final Sample) | Runs integrity/security/duplicate scan + creates 50-record stratified review sample | `mlx_data_7b_v3_2_9/` | `manual_review_{train,valid}_v1.txt`, `manual_review_sample_manifest_v1.json` | Final pre-CPT sign-off |

#### Instruction Dataset, Training, and Legacy Scripts

| Script | Stage | Purpose | Input | Output | When to Run |
|---|---|---|---|---|---|
| `scripts/prepare_dataset_sources.py` | 6a (SFT Sources) | Ranks extracted pages by 20 keywords (max 100 pages/doc) | `02_Preprocessed_Data/extracted_text/**/*.txt` | `03_Instruction_Dataset/source_material.txt` | Before instruction generation |
| `scripts/generate_dataset.py` | 6b (SFT Gen) | Generates 50 instruction-response pairs via local Ollama API (supports resume) | `03_Instruction_Dataset/source_material.txt`, `.env` (`LLM_MODEL`) | `03_Instruction_Dataset/instruction_dataset.jsonl` | After Ollama is running |
| `scripts/validate_dataset.py` | 7a (SFT Valid) | Checks schema, word/sentence counts, duplicates, templates; samples 15 records | `03_Instruction_Dataset/instruction_dataset.jsonl` | `06_Model_Evaluation/dataset_quality_report.txt`, `manual_review_sample.jsonl` | After dataset generation |
| `scripts/merge_reviewed_dataset.py` | 7b (SFT Merge) | Backs up dataset and merges 15 manually corrected records back into the 50-record file | `instruction_dataset.jsonl`, `manual_review_sample.jsonl`, `manual_review_sample_corrected.jsonl` | Updated `instruction_dataset.jsonl` + `instruction_dataset_backup.jsonl` | After manual review corrections |
| `05_Instruction_Finetuning/scripts/prepare_instruction_data.py` | 8 (SFT Format) | Formats `### Instruction:`/`### Response:` text and splits 41 train / 9 valid | `03_Instruction_Dataset/instruction_dataset.jsonl` | `05_Instruction_Finetuning/mlx_instruction_data_v1/` | Before LoRA instruction fine-tuning |
| `scripts/download_model.py` | Setup | Downloads `mlx-community/Qwen2.5-7B-4bit` locally via `huggingface_hub` | Hugging Face repo ID | `04_Continual_Pretraining/qwen2.5-7b-4bit/` | Immediately after cloning |
| `scripts/run_inference.py` | Inference | Runs single-prompt inference using Base, CPT, or Instruction adapter | Model + adapter + prompt | Stdout response | For interactive testing |
| `scripts/evaluate_models.py` | 10 (Evaluation) | Generates all 15 Base/CPT/Instruction comparison outputs across 5 scenarios | Model + adapters + 5 prompts | `06_Model_Evaluation/reproduced_outputs/*.txt` (or `final_outputs/` with `--overwrite`) | To reproduce model comparison |
| `04_Continual_Pretraining/test_cpt_v2.py` | Legacy / Exploratory | Runs 6 troubleshooting prompts on Base vs. `cpt_7b_v2_smoke` via `mlx_lm` | `04_Continual_Pretraining/qwen2.5-7b-4bit`, `cpt_7b_v2_smoke` | Stdout qualitative comparison | Earlier v2 CPT testing |
| `04_Continual_Pretraining/{config,prepare_tokens,train_smoke_test,test_model}.py` & `prepare_mlx_dataset.py` | Legacy (1.5B) | Earlier PyTorch/MPS (`Qwen/Qwen2.5-1.5B`) and v1 corpus experiments | `cleaned_corpus.txt` | `04_Continual_Pretraining/data/`, `mlx_data/` | Superseded by 7B MLX pipeline |
| `05_QLoRA_Finetuning/prepare_instruction_data.py` | Legacy / Unused | Formats `instruction_dataset.jsonl` into chat `messages` (38/6/6 split) | `03_Instruction_Dataset/instruction_dataset.jsonl` | `05_QLoRA_Finetuning/data/{train,valid,test}.jsonl` | Superseded by `05_Instruction_Finetuning` |

---

## 12. Installation and Environment Setup

### Prerequisites

- Mac with Apple Silicon (tested on MacBook Air M2, 16 GB unified memory, macOS ARM64).
- Python `3.12` (`.python-version` specifies `3.12`; verified with `3.12.7`).
- [`uv`](https://docs.astral.sh/uv/) for virtual environment and lockfile-reproducible dependency management.
- [Ollama](https://ollama.com/) (required **only** if regenerating `03_Instruction_Dataset/instruction_dataset.jsonl` from scratch).

### 1. Clone and Create Virtual Environment with `uv`

```bash
git clone <repository-url> Assignment_1A
cd Assignment_1A

# Install Python 3.12 (if needed) and sync exact dependencies from uv.lock
uv python install 3.12
uv sync
```

This creates `.venv/` using `pyproject.toml` and `uv.lock`, installing `mlx-lm[train]>=0.32.2` (which pulls `mlx`), `torch>=2.15.0`, `transformers>=5.27.1`, `datasets>=5.2.0`, `accelerate>=1.16.0`, `peft>=0.22.0`, `pypdf>=7.4.0`, `requests>=2.34.2`, and `numpy>=2.5.5`. (`scripts/generate_dataset.py` uses `python-dotenv` if installed and automatically falls back to a built-in `.env` parser otherwise.)

### 2. Local Model Placement (`Qwen2.5-7B-4bit`)

Because multi-gigabyte base model weights are excluded from Git via `.gitignore`, download `mlx-community/Qwen2.5-7B-4bit` into `04_Continual_Pretraining/qwen2.5-7b-4bit/` after cloning (no Hugging Face authentication token is required for this public Apache-2.0 repository):

```bash
.venv/bin/python scripts/download_model.py
```

### 3. Environment Variable Setup (Only for Instruction Dataset Regeneration)

`scripts/generate_dataset.py` reads `LLM_MODEL` from `.env` via `os.getenv("LLM_MODEL")`. Before regenerating the instruction dataset, copy `.env.example` to `.env`, set `LLM_MODEL`, and pull the corresponding Ollama model:

```bash
cp .env.example .env
ollama pull qwen2.5:7b
```

### 4. Running via the Jupyter Notebook

A standalone notebook [end_to_end_pipeline.ipynb](end_to_end_pipeline.ipynb) is included at the repository root. Open it in JupyterLab or VS Code using the `.venv` Python kernel (`uv run --with jupyter jupyter lab end_to_end_pipeline.ipynb`). By default, expensive training/generation flags are `False` so **Run All** safely inspects and verifies every dataset, audit, config, and evaluation output; set any `RUN_*` flag to `True` to re-execute that stage.

---

## 13. End-to-End Execution Guide

> **Reproduction vs. Already-Executed Artifacts:** All intermediate corpora, `mlx_data_7b_v3_2_9/`, CPT checkpoints, `instruction_lora_v1/`, and the 15 `final_outputs/` files **already exist** in this repository. Scripts such as `prepare_mlx_cpt_data_v3_2_8.py` and `build_cpt_dataset_v3_2_9.py` intentionally refuse to overwrite existing output directories—when reproducing from scratch, back up or target fresh directories.
>
> Steps marked **`[Reconstructed Command]`** reflect exact parameters verified in `adapter_config.json` and `.venv/.../mlx_lm/{lora,generate}.py`, because the original terminal invocation history was not saved in the repository.

### Step 1: Environment Setup
- **Purpose:** Verify `.venv` packages and Apple Silicon Metal availability.
- **Command:**
  ```bash
  uv sync
  .venv/bin/python -c "import mlx.core as mx, mlx_lm; print(mx.default_device())"
  ```
- **Expected Output / Success Condition:** Prints `Device(gpu, 0)` without import errors.

### Step 2: Source Document Preparation
- **Purpose:** Place official AWS and Linux PDFs under `01_Domain_Documents/`.
- **Expected Input:** PDFs in `01_Domain_Documents/AWS/` (`AWS_EC2_User_Guide.pdf`, `AWS_RDS_User_Guide.pdf`, `AWS_S3_User_Guide.pdf`) and `01_Domain_Documents/Linux/` (`Ubuntu_Server_Guide.pdf`).
- **Validation:** Verify all four PDFs exist and are non-empty.

### Step 3: PDF Extraction *(Already Executed)*
- **Purpose:** Convert PDF manuals to page-delimited UTF-8 text files.
- **Command:**
  ```bash
  .venv/bin/python scripts/extract_pdfs.py
  ```
- **Expected Input:** `01_Domain_Documents/**/*.pdf`.
- **Expected Output:** `02_Preprocessed_Data/extracted_text/{AWS,Linux}/*.txt` containing `===== PAGE <N> =====` headers.
- **Success Condition:** Prints `EXTRACTION SUMMARY` with non-zero extracted pages and characters for all 4 guides.

### Step 4: Corpus Cleaning *(Already Executed)*
- **Purpose:** Normalize extraction artifacts and filter boilerplate/short/TOC pages.
- **Command:**
  ```bash
  .venv/bin/python scripts/clean_corpus.py
  ```
- **Expected Input:** `02_Preprocessed_Data/extracted_text/**/*.txt`.
- **Expected Output:** `02_Preprocessed_Data/cleaned_corpus_v2.txt` and `02_Preprocessed_Data/corpus_cleaning_report_v2.txt`.
- **Success Condition:** Report confirms `16,120` retained pages, `39` skipped pages, and `3,394,282` words.

### Step 5: CPT Dataset Preparation (`v3.2.8` → `v3.2.9`) *(Already Executed)*
- **Purpose:** Sanitize secrets/keys, tokenize with local Qwen2.5-7B, create 80–500 token chunks, split deterministically by 10-page groups, and exclude 88 approved TOC chunks.
- **Commands:**
  ```bash
  # 5a. Build v3.2.8 baseline (will raise FileExistsError if mlx_data_7b_v3_2_8 already exists)
  .venv/bin/python scripts/prepare_mlx_cpt_data_v3_2_8.py

  # 5b. Scan and export TOC candidates for human review
  .venv/bin/python scripts/audit_toc_chunks_v3_2_9.py
  .venv/bin/python scripts/verify_toc_candidates_v3_2_9.py

  # 5c. Build v3.2.9 using 04_Continual_Pretraining/toc_exclusion_approvals.csv
  .venv/bin/python scripts/build_cpt_dataset_v3_2_9.py
  ```
- **Expected Input:** `cleaned_corpus_v2.txt`, `04_Continual_Pretraining/qwen2.5-7b-4bit`, and `04_Continual_Pretraining/toc_exclusion_approvals.csv`.
- **Expected Output:** `04_Continual_Pretraining/mlx_data_7b_v3_2_9/` (`15,711` train, `871` valid, `source_manifest.jsonl`, `exclusion_manifest.jsonl`, `integrity_audit.json`).
- **Success Condition:** `build_cpt_dataset_v3_2_9.py` exits 0 and prints `"passed": true`.

### Step 6: CPT Dataset Validation *(Already Executed)*
- **Purpose:** Run read-only security, duplicate, and SHA-256 manifest audits and generate a 50-record stratified manual-review sample.
- **Commands:**
  ```bash
  .venv/bin/python scripts/audit_cpt_v3_2_9.py
  .venv/bin/python scripts/final_audit_and_sample_v3_2_9.py
  ```
- **Expected Input:** `04_Continual_Pretraining/mlx_data_7b_v3_2_9/{train.jsonl,valid.jsonl,source_manifest.jsonl}`.
- **Expected Output:** `manual_review_train_v1.txt` (40 records), `manual_review_valid_v1.txt` (10 records), `manual_review_sample_manifest_v1.json`.
- **Success Condition:** `final_audit_and_sample_v3_2_9.py` exits `0` with all integrity checks reporting `PASS` (note: the stricter `audit_cpt_v3_2_9.py` exits `2` due to 18 documentation-placeholder matches—classified in `security_findings_classification_v1.json`—and 3 exact-duplicate groups in `train.jsonl`).

### Step 7: Continual Pre-Training Smoke Test *(Already Executed)* `[Reconstructed Command]`
- **Purpose:** Verify MLX-LM LoRA CPT runs cleanly on 16 GB Apple Silicon for 10 iterations.
- **Command** *(reconstructed from `04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_smoke/adapter_config.json`)*:
  ```bash
  .venv/bin/mlx_lm.lora \
    --model 04_Continual_Pretraining/qwen2.5-7b-4bit \
    --train \
    --data 04_Continual_Pretraining/mlx_data_7b_v3_2_9 \
    --fine-tune-type lora \
    --num-layers 16 \
    --batch-size 1 \
    --iters 10 \
    --learning-rate 1e-5 \
    --steps-per-report 1 \
    --steps-per-eval 5 \
    --val-batches 2 \
    --save-every 5 \
    --max-seq-length 512 \
    --grad-checkpoint \
    --adapter-path 04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_smoke \
    --seed 0
  ```
- **Expected Output:** Checkpoints `0000005_adapters.safetensors`, `0000010_adapters.safetensors`, and `adapters.safetensors`.
- **Success Condition:** Completes 10 iterations without OOM and saves `0000010_adapters.safetensors`.

### Step 8: Main CPT Training *(Already Executed)* `[Reconstructed Command]`
- **Purpose:** Continue CPT for 200 iterations from the smoke-test iteration 10 adapter.
- **Command** *(reconstructed from `04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_run1/adapter_config.json`)*:
  ```bash
  .venv/bin/mlx_lm.lora \
    --model 04_Continual_Pretraining/qwen2.5-7b-4bit \
    --train \
    --data 04_Continual_Pretraining/mlx_data_7b_v3_2_9 \
    --fine-tune-type lora \
    --num-layers 16 \
    --batch-size 1 \
    --iters 200 \
    --learning-rate 1e-5 \
    --steps-per-report 10 \
    --steps-per-eval 50 \
    --val-batches 2 \
    --save-every 50 \
    --max-seq-length 512 \
    --grad-checkpoint \
    --resume-adapter-file 04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_smoke/0000010_adapters.safetensors \
    --adapter-path 04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_run1 \
    --seed 0
  ```
- **Expected Output:** Checkpoints at iterations `50`, `100`, `150`, and `200` inside `04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_run1/`.
- **Success Condition:** All 4 checkpoints saved and validation losses logged at each 50-iteration interval.

### Step 9: CPT Adapter Selection *(Already Executed)*
- **Purpose:** Stage the lowest-validation-loss CPT checkpoint (iteration 50, validation loss `0.830`) for evaluation and instruction fine-tuning.
- **Command:**
  ```bash
  mkdir -p 04_Continual_Pretraining/evaluation/cpt_iter50
  cp 04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_run1/adapter_config.json \
     04_Continual_Pretraining/evaluation/cpt_iter50/adapter_config.json
  cp 04_Continual_Pretraining/checkpoints/cpt_7b_v3_2_9_run1/0000050_adapters.safetensors \
     04_Continual_Pretraining/evaluation/cpt_iter50/adapters.safetensors
  ```
- **Success Condition:** `04_Continual_Pretraining/evaluation/cpt_iter50/adapters.safetensors` matches `0000050_adapters.safetensors` by SHA-256 (`b28c2c47...`).

### Step 10: Instruction Dataset Generation *(Already Executed)*
- **Purpose:** Extract top keyword-scoring pages and generate 50 instruction-response pairs via local Ollama.
- **Commands:**
  ```bash
  .venv/bin/python scripts/prepare_dataset_sources.py
  # Requires LLM_MODEL set in .env (cp .env.example .env) and Ollama running on localhost:11434
  .venv/bin/python scripts/generate_dataset.py
  ```
- **Expected Input:** `02_Preprocessed_Data/extracted_text/**/*.txt` → `03_Instruction_Dataset/source_material.txt`.
- **Expected Output:** `03_Instruction_Dataset/instruction_dataset.jsonl` (50 JSONL records).
- **Success Condition:** `Total records: 50` printed upon completion.

### Step 11: Instruction Dataset Validation and Review Merge *(Already Executed)*
- **Purpose:** Validate dataset schema/length/diversity, export 15-record review sample, and merge human corrections.
- **Commands:**
  ```bash
  .venv/bin/python scripts/validate_dataset.py
  # After reviewing manual_review_sample.jsonl -> manual_review_sample_corrected.jsonl:
  .venv/bin/python scripts/merge_reviewed_dataset.py
  # Re-run validation on the merged dataset:
  .venv/bin/python scripts/validate_dataset.py
  ```
- **Expected Output:** `06_Model_Evaluation/dataset_quality_report.txt`, `06_Model_Evaluation/manual_review_sample.jsonl`, and updated `03_Instruction_Dataset/instruction_dataset.jsonl` (`+` backup).
- **Success Condition:** `dataset_quality_report.txt` reports `No automated validation issues found.`

### Step 12: Instruction Dataset Formatting and Splitting *(Already Executed)*
- **Purpose:** Format records into `### Instruction:` / `### Response:` completions and split into 41 train / 9 valid.
- **Command:**
  ```bash
  .venv/bin/python 05_Instruction_Finetuning/scripts/prepare_instruction_data.py
  ```
- **Expected Input:** `03_Instruction_Dataset/instruction_dataset.jsonl`.
- **Expected Output:** `05_Instruction_Finetuning/mlx_instruction_data_v1/{train.jsonl,valid.jsonl,source_manifest.jsonl}`.
- **Success Condition:** Prints `Training records: 41`, `Validation records: 9`.

### Step 13: LoRA Instruction Fine-Tuning *(Already Executed)* `[Reconstructed Command]`
- **Purpose:** Fine-tune the selected CPT adapter (`cpt_iter50`) on the 41 instruction training records for 40 iterations.
- **Command** *(reconstructed from `05_Instruction_Finetuning/checkpoints/instruction_lora_v1/adapter_config.json`)*:
  ```bash
  .venv/bin/mlx_lm.lora \
    --model 04_Continual_Pretraining/qwen2.5-7b-4bit \
    --train \
    --data 05_Instruction_Finetuning/mlx_instruction_data_v1 \
    --fine-tune-type lora \
    --num-layers 16 \
    --batch-size 1 \
    --iters 40 \
    --learning-rate 1e-5 \
    --steps-per-report 5 \
    --steps-per-eval 10 \
    --val-batches -1 \
    --save-every 10 \
    --max-seq-length 512 \
    --grad-checkpoint \
    --resume-adapter-file 04_Continual_Pretraining/evaluation/cpt_iter50/adapters.safetensors \
    --adapter-path 05_Instruction_Finetuning/checkpoints/instruction_lora_v1 \
    --seed 0
  ```
- **Expected Output:** Checkpoints `0000010`–`0000040_adapters.safetensors` and final `adapters.safetensors` in `05_Instruction_Finetuning/checkpoints/instruction_lora_v1/`.
- **Success Condition:** Validation loss drops across evaluations (`2.696` → `1.967`) and `adapters.safetensors` is saved.

### Step 14: Model Inference
- **Purpose:** Run troubleshooting prompts against Base, CPT, or Instruction-Tuned configurations.
- **Command:** Use `scripts/run_inference.py` or `mlx_lm.generate` (see [Section 14](#14-inference-and-usage-instructions)):
  ```bash
  .venv/bin/python scripts/run_inference.py --mode instruction
  ```

### Step 15: Base / CPT / Instruction Model Comparison
- **Purpose:** Generate side-by-side responses across the 5 infrastructure scenarios for all 3 model configurations.
- **Command:**
  ```bash
  # Writes 15 comparison files to 06_Model_Evaluation/reproduced_outputs/ (pass --overwrite to update final_outputs/)
  .venv/bin/python scripts/evaluate_models.py
  ```
- **Expected Output:** 15 `.txt` files (`5` scenarios × `3` configurations); the baseline comparison outputs are already preserved in `06_Model_Evaluation/final_outputs/`.

### Step 16: Final Evaluation and Report Review
- **Purpose:** Compare the 15 generated outputs qualitatively across accuracy, command specificity, and formatting.
- **Expected Input:** `06_Model_Evaluation/final_outputs/*.txt`.
- **Expected Output:** Qualitative findings documented in Section 10 (no automated evaluation report script exists in the repository; `07_Assignment_Report/` is currently empty).

---

## 14. Inference and Usage Instructions

### Verified Model and Adapter Paths

| Configuration | Base Model Path | Adapter Path |
|---|---|---|
| **Base Model** | `04_Continual_Pretraining/qwen2.5-7b-4bit` | *(none)* |
| **CPT-Adapted Model (Iter 50)** | `04_Continual_Pretraining/qwen2.5-7b-4bit` | `04_Continual_Pretraining/evaluation/cpt_iter50` |
| **Final Instruction-Tuned Model** | `04_Continual_Pretraining/qwen2.5-7b-4bit` | `05_Instruction_Finetuning/checkpoints/instruction_lora_v1` |

> **Important:** When running the final instruction-tuned model, pass **only** `--adapter-path 05_Instruction_Finetuning/checkpoints/instruction_lora_v1`. Because `instruction_lora_v1` was initialized from `cpt_iter50/adapters.safetensors`, it already incorporates the continued pre-training weights. Also pass `--ignore-chat-template` when using the `### Instruction:` / `### Response:` prompt format, because `instruction_lora_v1` was trained on raw completion text rather than chat templates.

### CLI Inference (`mlx_lm.generate`)

*(Flags verified against `.venv/lib/python3.12/site-packages/mlx_lm/generate.py`; default `--temp` is `0.0`.)*

```bash
# 1. Base model
.venv/bin/mlx_lm.generate \
  --model 04_Continual_Pretraining/qwen2.5-7b-4bit \
  --ignore-chat-template \
  --max-tokens 300 \
  --prompt $'### Instruction:\nAn EC2 instance is failing system status checks. How should I diagnose and recover it?\n\n### Response:\n'

# 2. CPT-adapted model (iteration 50)
.venv/bin/mlx_lm.generate \
  --model 04_Continual_Pretraining/qwen2.5-7b-4bit \
  --adapter-path 04_Continual_Pretraining/evaluation/cpt_iter50 \
  --ignore-chat-template \
  --max-tokens 300 \
  --prompt $'### Instruction:\nAn EC2 instance is failing system status checks. How should I diagnose and recover it?\n\n### Response:\n'

# 3. Final instruction-tuned model
.venv/bin/mlx_lm.generate \
  --model 04_Continual_Pretraining/qwen2.5-7b-4bit \
  --adapter-path 05_Instruction_Finetuning/checkpoints/instruction_lora_v1 \
  --ignore-chat-template \
  --max-tokens 300 \
  --prompt $'### Instruction:\nAn EC2 instance is failing system status checks. How should I diagnose and recover it?\n\n### Response:\n'
```

### Python Inference (`mlx_lm`)

Following the pattern in `04_Continual_Pretraining/test_cpt_v2.py`:

```python
from mlx_lm import load, generate

MODEL_PATH = "04_Continual_Pretraining/qwen2.5-7b-4bit"
ADAPTER_PATH = "05_Instruction_Finetuning/checkpoints/instruction_lora_v1"

model, tokenizer = load(MODEL_PATH, adapter_path=ADAPTER_PATH)

prompt = (
    "### Instruction:\n"
    "An Ubuntu Linux server is running out of disk space. How do you identify the largest directories and investigate log growth safely?\n\n"
    "### Response:\n"
)

response = generate(
    model,
    tokenizer,
    prompt=prompt,
    max_tokens=300,
    verbose=False,
)
print(response)
```

### Example Troubleshooting Prompts

1. **AWS EC2 Instance Status Checks:**
   `An EC2 instance has failed its system status checks. Explain how to diagnose the cause and recover the instance.`
2. **Linux Disk Utilization:**
   `A Linux server is running out of disk space. Explain how to identify the largest directories and files, investigate log growth, and resolve the issue safely.`
3. **Kubernetes `CrashLoopBackOff`:**
   `A Kubernetes pod is stuck in CrashLoopBackOff. Which kubectl commands should you run first and what are the most common root causes?`
4. **Jenkins Build Failures:**
   `A Jenkins deployment pipeline failed during the deploy stage. Walk through how to investigate console output, credentials, SSH connectivity, and target server status.`
5. **CloudWatch / Monitoring Alerts:**
   `A CloudWatch alarm triggered for sustained high CPU utilization on an EC2 instance. How should an engineer investigate and mitigate the alert?`

### Interpreting Outputs & Operational Caution

- Outputs should be treated as **preliminary troubleshooting suggestions**, not authoritative runbooks.
- Always verify every suggested AWS CLI subcommand, flag, or Linux destructive command (`rm`, `truncate`, volume/instance stop-start) against official documentation before execution—evaluation showed hallucinated CLI commands (e.g., `describe-instance-health`) and occasional short/truncated answers.

---

## 15. Troubleshooting and Known Limitations

The following issues and constraints were observed directly during development and evaluation:

1. **1.5B Model Instability (`Qwen2.5-1.5B`):** Early experiments with `04_Continual_Pretraining/quantized_model/` (`Qwen2.5-1.5B` 4-bit) produced repetitive and unstable text completions, motivating the switch to `Qwen2.5-7B-4bit`.
2. **16 GB Apple Silicon Memory Constraints:** Running a 7B model on 16 GB unified memory required 4-bit quantization, `batch_size = 1`, `max_seq_length = 512`, `num_layers = 16`, and `grad_checkpoint = true`. Training without gradient checkpointing or with larger batches/context windows risks swap pressure or OOM failures on 16 GB Macs.
3. **PDF Extraction Noise:** `pypdf` extraction introduced merged table columns, concatenated identifiers, broken code blocks, and malformed or truncated JSON policy examples that cleaning heuristics only partially mitigate.
4. **Small CPT Validation Sample (`val_batches = 2`):** Evaluating only 2 validation batches per 50 iterations makes CPT validation loss noisy and insufficient for statistically strong conclusions about CPT convergence or generalization.
5. **Small, Single-Source Instruction Dataset (`50` EC2-Only Records):** Because `generate_dataset.py` consumed pages sequentially starting from index 0, all 50 records in `instruction_dataset.jsonl` come from `AWS_EC2_User_Guide.txt`. Only 15 of the 50 records have documented manual review against source pages.
6. **Over-Conciseness and Trailing Degeneration in `instruction_lora_v1`:** Training with `mask_prompt = false` on 41 short (~40–55 word) EC2 answers caused the instruction adapter to compress answers excessively (dropping concrete CLI commands) and emit a trailing EC2 metadata/repetition artifact on the out-of-distribution Jenkins prompt (`jenkins_pipeline_instruction.txt`).
7. **Small Qualitative Evaluation Scope & Token Caps:** The final comparison covers only 5 scenarios (15 files), uses qualitative inspection rather than an automated benchmark rubric, and shows mid-sentence cutoffs on 6 Base/CPT outputs due to generation token limits.
8. **Hardware Requirement for Live Runs:** Training and inference scripts use `mlx` / `mlx-lm` and require an Apple Silicon Mac (non-Apple-Silicon systems can inspect datasets, run preprocessing/audits, and view the notebook outputs, but cannot execute MLX Metal kernels).

Taken together, these limitations mean the project validates the **end-to-end engineering mechanics** of local LLM adaptation, but **does not** provide statistically generalizable evidence of accuracy gains across Linux, Kubernetes, Jenkins, RDS, or S3.

---

## 16. Results and Conclusion

### Verified End-to-End Metrics Summary

| Stage | Artifact / Metric | Verified Result |
|---|---|---|
| Domain Corpus Cleaning | `cleaned_corpus_v2.txt` | **16,120** retained pages, **3,394,282** words (across 4 PDFs) |
| CPT Dataset (`v3.2.9`) | `mlx_data_7b_v3_2_9/` | **16,582** chunks (**15,711** train / **871** valid; 88 TOC chunks excluded) |
| CPT Smoke Test | `cpt_7b_v3_2_9_smoke/` | **10** iterations completed; checkpoints at 5 & 10 |
| Main CPT Run | `cpt_7b_v3_2_9_run1/` | **200** continuation iterations; checkpoints at 50, 100, 150, 200 |
| Selected CPT Adapter | `evaluation/cpt_iter50/` | Iteration 50 selected (**0.830** validation loss vs. 1.206 start) |
| Instruction Dataset | `instruction_dataset.jsonl` | **50** records (**21** factual, **17** procedural, **12** comparative; 15 manually reviewed) |
| Instruction SFT Split | `mlx_instruction_data_v1/` | **41** training records / **9** validation records (`50` manifest entries) |
| Instruction LoRA Training | `instruction_lora_v1/` | **40** iterations; validation loss reduced from **2.696** to **1.967** |
| Final Evaluation | `final_outputs/` | **5** scenarios × **3** models = **15** qualitative output files |

### Conclusion

This project successfully implements and documents an end-to-end domain-specific LLM adaptation workflow—spanning raw PDF extraction, security-sanitized continual pre-training data engineering, MLX-LM 4-bit LoRA continual pre-training, synthetic instruction dataset generation and partial human review, LoRA instruction fine-tuning, and multi-model qualitative evaluation—running completely locally on a 16 GB Apple M2 MacBook Air. While training metrics confirm pipeline execution and loss reduction during instruction fine-tuning, the small dataset size, narrow EC2 instruction coverage, and observed qualitative artifacts underscore that the system remains an experimental prototype rather than a production-ready assistant or proven improvement over the base model.

---

## 17. Future Improvements *(Planned / Not Yet Implemented)*

- **Expand and Diversify the Instruction Dataset:** Generate and manually verify hundreds/thousands of instruction pairs spanning `AWS_RDS_User_Guide.txt`, `AWS_S3_User_Guide.txt`, `Ubuntu_Server_Guide.txt`, Kubernetes, Jenkins, and monitoring—fixing sequential single-document sampling in `generate_dataset.py`.
- **Full Source-Grounded Verification:** Complete manual source-page verification across all instruction records rather than only a 15-record sample.
- **Enable Prompt Loss Masking & Balanced Answer Lengths:** Train instruction LoRA with `--mask-prompt` enabled and include longer, command-rich troubleshooting walkthroughs so the model retains actionable CLI commands and avoids EOS/metadata degeneration.
- **Increase Validation Coverage:** Use larger, statistically meaningful validation sets for CPT (`--val-batches -1` or a dedicated stratified subset) and evaluate perplexity across held-out pages per domain.
- **Standardized Quantitative Evaluation Rubric:** Add a scored rubric (accuracy, completeness, command validity, safety, hallucination rate) and reproducible evaluation runner script in `06_Model_Evaluation/`.
- **Hallucination & Command Safety Checks:** Automate validation of generated `aws` and `kubectl` CLI subcommands against official schemas and flag potentially destructive shell operations.
- **Add Retrieval-Augmented Generation (RAG):** Pair the adapted model with vector/hybrid retrieval over `cleaned_corpus_v2.txt` and live runbooks so exact flags and error codes are grounded at inference time.
- **Add Missing Domain Sources:** Populate `01_Domain_Documents/{Jenkins,Kubernetes,Monitoring}` with official documentation before retraining.
- **Quantization, Inference Optimization & Model Comparisons:** Benchmark 4-bit vs. 8-bit/FP16 adapters, tune generation parameters (`max_tokens`, repetition penalty), and compare against Qwen2.5-Instruct or other domain-adapted baselines.
- **API / Web Interface & Quantitative Evaluation:** Expose inference via `mlx_lm.server` or a lightweight helpdesk UI, and add automated scoring metrics alongside `scripts/evaluate_models.py`.

---

## 18. References

- **Source Documentation Used in `01_Domain_Documents/`:**
  - *Amazon EC2 User Guide* (`01_Domain_Documents/AWS/AWS_EC2_User_Guide.pdf`)
  - *Amazon RDS User Guide* (`01_Domain_Documents/AWS/AWS_RDS_User_Guide.pdf`)
  - *Amazon S3 User Guide* (`01_Domain_Documents/AWS/AWS_S3_User_Guide.pdf`)
  - *Ubuntu Server Guide* (`01_Domain_Documents/Linux/Ubuntu_Server_Guide.pdf`)
- **Models (Referenced in Local Model Cards & Configs):**
  - `mlx-community/Qwen2.5-7B-4bit`: <https://huggingface.co/mlx-community/Qwen2.5-7B-4bit>
  - `Qwen/Qwen2.5-7B`: <https://huggingface.co/Qwen/Qwen2.5-7B>
  - `Qwen/Qwen2.5-1.5B`: <https://huggingface.co/Qwen/Qwen2.5-1.5B>
- **Frameworks Used:**
  - MLX (`0.32.5`) and MLX-LM (`0.32.2`) — Apple Silicon ML framework and LLM fine-tuning/inference toolkit (URLs not stored in repository; installed via `uv` / PyPI).
  - PyTorch (`2.15.0`), Hugging Face Transformers (`5.27.1`), Datasets (`5.2.0`), Accelerate (`1.16.0`), PEFT (`0.22.0`), `pypdf` (`7.4.0`), Ollama local chat API.
