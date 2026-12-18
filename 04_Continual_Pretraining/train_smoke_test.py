import gc
import json
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM

from config import (
    MODEL_NAME,
    TRAIN_FILE,
    VALIDATION_FILE,
    OUTPUT_DIR,
    BATCH_SIZE,
    GRADIENT_ACCUMULATION_STEPS,
    LEARNING_RATE,
    MAX_TRAIN_STEPS,
    MAX_VALIDATION_STEPS,
)

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def load_batch(data, index):
    batch = data[index:index + BATCH_SIZE]
    input_ids = torch.tensor(batch.astype(np.int64), dtype=torch.long)
    return input_ids.to(DEVICE)


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("Device:", DEVICE)
    print("Loading training data...")

    train_data = np.load(TRAIN_FILE, mmap_mode="r")
    val_data = np.load(VALIDATION_FILE, mmap_mode="r")

    print("Loading model:", MODEL_NAME)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        dtype=torch.float32,
        low_cpu_mem_usage=True,
    )

    model.to(DEVICE)
    model.train()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.01,
    )

    optimizer.zero_grad(set_to_none=True)

    print("\nStarting smoke test...")
    print("Maximum training steps:", MAX_TRAIN_STEPS)

    train_losses = []

    for step in range(MAX_TRAIN_STEPS):
        batch_index = (step * BATCH_SIZE) % len(train_data)
        input_ids = load_batch(train_data, batch_index)

        outputs = model(
            input_ids=input_ids,
            labels=input_ids,
        )

        loss = outputs.loss / GRADIENT_ACCUMULATION_STEPS
        loss.backward()

        if (step + 1) % GRADIENT_ACCUMULATION_STEPS == 0:
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)

        train_losses.append(outputs.loss.item())

        print(
            f"Step {step + 1}/{MAX_TRAIN_STEPS} "
            f"| Loss: {outputs.loss.item():.4f}"
        )

        del outputs, input_ids, loss

    # Apply the final accumulated gradient if needed.
    if MAX_TRAIN_STEPS % GRADIENT_ACCUMULATION_STEPS:
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)

    print("\nRunning validation...")

    model.eval()
    validation_losses = []

    with torch.no_grad():
        for step in range(MAX_VALIDATION_STEPS):
            batch_index = (step * BATCH_SIZE) % len(val_data)
            input_ids = load_batch(val_data, batch_index)

            outputs = model(
                input_ids=input_ids,
                labels=input_ids,
            )

            validation_losses.append(outputs.loss.item())

            print(
                f"Validation {step + 1}/{MAX_VALIDATION_STEPS} "
                f"| Loss: {outputs.loss.item():.4f}"
            )

            del outputs, input_ids

    checkpoint_dir = OUTPUT_DIR / "smoke_test_checkpoint"
    model.save_pretrained(checkpoint_dir)

    results = {
        "model": MODEL_NAME,
        "device": str(DEVICE),
        "training_steps": MAX_TRAIN_STEPS,
        "training_loss": train_losses,
        "validation_loss": validation_losses,
        "mean_training_loss": float(np.mean(train_losses)),
        "mean_validation_loss": float(np.mean(validation_losses)),
    }

    report_path = OUTPUT_DIR / "smoke_test_results.json"
    report_path.write_text(json.dumps(results, indent=4))

    print("\nSmoke test completed.")
    print("Mean training loss:", results["mean_training_loss"])
    print("Mean validation loss:", results["mean_validation_loss"])
    print("Checkpoint:", checkpoint_dir)
    print("Report:", report_path)

    del model, optimizer
    gc.collect()

    if DEVICE.type == "mps":
        torch.mps.empty_cache()


if __name__ == "__main__":
    main()