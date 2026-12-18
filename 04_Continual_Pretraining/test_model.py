import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

MODEL_NAME = "Qwen/Qwen2.5-1.5B"

print("=" * 55)
print("QWEN MODEL COMPATIBILITY TEST")
print("=" * 55)

print("MPS available:", torch.backends.mps.is_available())

device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

print(f"Selected device: {device}")
print(f"Loading model: {MODEL_NAME}")

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16,
    low_cpu_mem_usage=True
)

model.to(device)
model.eval()

prompt = "Explain the purpose of an AWS EC2 security group."

inputs = tokenizer(prompt, return_tensors="pt").to(device)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False
    )

response = tokenizer.decode(
    outputs[0],
    skip_special_tokens=True
)

print("\nMODEL RESPONSE:")
print(response)

if device.type == "mps":
    print("\nMPS allocated memory:",
          round(torch.mps.current_allocated_memory() / (1024**3), 2),
          "GB")

print("\nModel loading and inference test completed.")