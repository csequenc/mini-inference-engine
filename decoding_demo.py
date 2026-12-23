import torch
import time
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name
)

model.eval()

prompt = "The capital of India is"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

input_ids = inputs["input_ids"]

print("Input IDs:", input_ids)
print("Input shape:", input_ids.shape)

max_new_tokens = 30

input_length = input_ids.shape[1]
step_latencies = []

start = time.perf_counter()

with torch.inference_mode():

    for _ in range(max_new_tokens):

        step_start = time.perf_counter()

        outputs = model(
            input_ids=input_ids,
            use_cache=False
        )

        next_token_logits = outputs.logits[:, -1, :]

        next_token = torch.argmax(
            next_token_logits,
            dim=-1,
            keepdim=True
        )

        input_ids = torch.cat(
            [input_ids, next_token],
            dim=1
        )

        step_end = time.perf_counter()

        step_latencies.append(
            step_end - step_start
        )

        if next_token.item() == tokenizer.eos_token_id:
            break

end = time.perf_counter()

generated_tokens = input_ids[0, input_length:]

total_latency = end - start
output_tokens = len(generated_tokens)

print(tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
))

print("Output tokens:", output_tokens)
print("Total latency:", total_latency)
print("Throughput:", output_tokens / total_latency)
print("TTFT:", step_latencies[0])

for i, latency in enumerate(step_latencies):
    print(f"Step {i + 1}: {latency * 1000:.2f} ms")