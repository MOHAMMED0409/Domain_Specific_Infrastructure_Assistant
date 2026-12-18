#!/usr/bin/env python3
"""Evaluate Base, CPT, and Instruction-Tuned models across 5 troubleshooting scenarios."""

import argparse
import gc
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = ROOT / "04_Continual_Pretraining" / "qwen2.5-7b-4bit"

CONFIGS = {
    "base": None,
    "cpt": ROOT / "04_Continual_Pretraining" / "evaluation" / "cpt_iter50",
    "instruction": ROOT / "05_Instruction_Finetuning" / "checkpoints" / "instruction_lora_v1",
}

SCENARIOS = {
    "aws_ec2": (
        "An AWS EC2 instance has failed its system status checks. "
        "Explain how to diagnose the issue using AWS CLI commands, "
        "possible causes, and recovery steps."
    ),
    "linux_disk": (
        "A Linux server is running out of disk space. Explain how to identify "
        "the largest directories and files, investigate log growth, and resolve "
        "the issue safely."
    ),
    "kubernetes_pod": (
        "A Kubernetes pod is stuck in CrashLoopBackOff. Explain which kubectl "
        "commands to run to diagnose the issue and list common root causes."
    ),
    "jenkins_pipeline": (
        "A Jenkins deployment pipeline failed during deployment. Explain how to "
        "investigate the console output, credentials, SSH connectivity, "
        "deployment scripts, and target server status."
    ),
    "monitoring_alert": (
        "A monitoring alert triggered for sustained high CPU utilization on an "
        "EC2 instance. Explain how to investigate the issue using CloudWatch "
        "and take corrective action."
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run 5-scenario qualitative evaluation across Base, CPT, and Instruction models."
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "06_Model_Evaluation" / "reproduced_outputs",
        help="Directory where the 15 output .txt files are written.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Allow writing into 06_Model_Evaluation/final_outputs directly.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=300,
        help="Maximum tokens per generation (default: 300).",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    out_dir = (
        ROOT / "06_Model_Evaluation" / "final_outputs"
        if args.overwrite
        else args.output_dir.resolve()
    )

    if not (BASE_MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(
            f"Base model not found at {BASE_MODEL_DIR}. "
            "Run '.venv/bin/python scripts/download_model.py' first."
        )

    for name, adapter_dir in CONFIGS.items():
        if adapter_dir is not None and not (adapter_dir / "adapters.safetensors").is_file():
            raise FileNotFoundError(f"Missing adapter for '{name}': {adapter_dir}")

    from mlx_lm import generate, load

    out_dir.mkdir(parents=True, exist_ok=True)

    for config_name, adapter_dir in CONFIGS.items():
        print(f"\nLoading {config_name} configuration...")
        model, tokenizer = load(
            str(BASE_MODEL_DIR),
            adapter_path=str(adapter_dir) if adapter_dir is not None else None,
        )

        for scenario_key, question in SCENARIOS.items():
            prompt = f"### Instruction:\n{question}\n\n### Response:\n"
            response = generate(
                model,
                tokenizer,
                prompt=prompt,
                max_tokens=args.max_tokens,
                verbose=False,
            )
            out_file = out_dir / f"{scenario_key}_{config_name}.txt"
            out_file.write_text("\n" + response.strip() + "\n", encoding="utf-8")
            print(f"  Saved: {out_file.name}")

        del model, tokenizer
        gc.collect()

    print(f"\nEvaluation complete. 15 files written to: {out_dir}")


if __name__ == "__main__":
    main()
