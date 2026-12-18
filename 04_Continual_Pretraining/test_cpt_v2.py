from mlx_lm import load, generate

MODEL = "04_Continual_Pretraining/qwen2.5-7b-4bit"

ADAPTER = (
    "04_Continual_Pretraining/checkpoints/"
    "cpt_7b_v2_smoke"
)

PROMPTS = [
    "Explain the difference between EC2 system status checks and instance status checks.",

    "Explain how Amazon RDS automated backups work and how point-in-time recovery is used.",

    "Explain how to use journalctl to view logs for the SSH service on Ubuntu Linux.",

    "An EC2 instance has failed its system status checks. Explain the troubleshooting steps an administrator should follow.",

    "An AWS EC2 instance is experiencing high CPU utilization. Explain how to investigate the issue using CloudWatch and Linux commands.",

    "Explain how to investigate a Linux server that is running out of disk space.",
]


def run_tests(adapter_path=None):

    print("\nLoading model...")

    model, tokenizer = load(
        MODEL,
        adapter_path=adapter_path,
    )

    for prompt in PROMPTS:

        print("\n" + "=" * 70)
        print("PROMPT:", prompt)
        print("-" * 70)

        response = generate(
            model,
            tokenizer,
            prompt=prompt,
            max_tokens=250,
            verbose=False,
        )

        print(response)

    del model
    del tokenizer


if __name__ == "__main__":

    print("\n========== BASE MODEL ==========")
    run_tests()

    print("\n========== CPT V2 ADAPTER ==========")
    run_tests(ADAPTER)