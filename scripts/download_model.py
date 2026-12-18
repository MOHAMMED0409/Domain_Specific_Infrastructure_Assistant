#!/usr/bin/env python3
"""Download the quantized Qwen2.5-7B-4bit MLX model for local training and inference."""

import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REPO_ID = "mlx-community/Qwen2.5-7B-4bit"
DEFAULT_LOCAL_DIR = ROOT / "04_Continual_Pretraining" / "qwen2.5-7b-4bit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Download Qwen2.5-7B-4bit MLX model weights."
    )
    parser.add_argument(
        "--repo-id",
        default=DEFAULT_REPO_ID,
        help=f"Hugging Face repository ID (default: {DEFAULT_REPO_ID}).",
    )
    parser.add_argument(
        "--local-dir",
        type=Path,
        default=DEFAULT_LOCAL_DIR,
        help=f"Destination directory (default: {DEFAULT_LOCAL_DIR}).",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if config.json and model.safetensors already exist.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    target_dir = args.local_dir.resolve()
    config_file = target_dir / "config.json"
    weights_file = target_dir / "model.safetensors"

    if not args.force and config_file.is_file() and weights_file.is_file():
        print(f"Model already present at {target_dir}. Skipping download (use --force to override).")
        return

    target_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {args.repo_id} to {target_dir} ...")
    snapshot_download(
        repo_id=args.repo_id,
        local_dir=str(target_dir),
    )
    print("Model download completed.")


if __name__ == "__main__":
    main()
