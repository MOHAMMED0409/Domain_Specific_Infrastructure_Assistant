#!/usr/bin/env python3
"""Run local MLX-LM inference with the Base, CPT, or Instruction-Tuned adapter."""

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BASE_MODEL_DIR = ROOT / "04_Continual_Pretraining" / "qwen2.5-7b-4bit"
ADAPTER_PATHS = {
    "base": None,
    "cpt": ROOT / "04_Continual_Pretraining" / "evaluation" / "cpt_iter50",
    "instruction": ROOT / "05_Instruction_Finetuning" / "checkpoints" / "instruction_lora_v1",
}

DEFAULT_PROMPT = (
    "An EC2 instance has failed its system status checks. "
    "Explain how to diagnose the cause and recover the instance."
)


def format_prompt(question: str, raw: bool) -> str:
    """Wrap question in the instruction-tuning template unless raw mode is requested."""
    if raw:
        return question
    return f"### Instruction:\n{question.strip()}\n\n### Response:\n"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run troubleshooting inference using MLX-LM."
    )
    parser.add_argument(
        "--mode",
        choices=("base", "cpt", "instruction"),
        default="instruction",
        help="Model configuration to run (default: instruction).",
    )
    parser.add_argument(
        "--prompt",
        default=DEFAULT_PROMPT,
        help="Troubleshooting prompt to send to the model.",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=300,
        help="Maximum tokens to generate (default: 300).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Pass prompt as-is without ### Instruction:/### Response: wrapping.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    if not (BASE_MODEL_DIR / "config.json").is_file():
        raise FileNotFoundError(
            f"Base model not found at {BASE_MODEL_DIR}. "
            "Run '.venv/bin/python scripts/download_model.py' first."
        )

    adapter_dir = ADAPTER_PATHS[args.mode]
    if adapter_dir is not None and not (adapter_dir / "adapters.safetensors").is_file():
        raise FileNotFoundError(
            f"Adapter weights not found at {adapter_dir}."
        )

    from mlx_lm import generate, load

    print(f"Loading model ({args.mode})...")
    model, tokenizer = load(
        str(BASE_MODEL_DIR),
        adapter_path=str(adapter_dir) if adapter_dir is not None else None,
    )

    formatted_prompt = format_prompt(args.prompt, args.raw)
    response = generate(
        model,
        tokenizer,
        prompt=formatted_prompt,
        max_tokens=args.max_tokens,
        verbose=False,
    )

    print("\n" + "=" * 70)
    print(f"MODE: {args.mode.upper()}")
    print("=" * 70)
    print(response.strip())


if __name__ == "__main__":
    main()
