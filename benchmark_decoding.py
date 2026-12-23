import time
import torch
import statistics

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

model.eval()

prompt = "Artificial intelligence is a field of computer science"

input_ids = tokenizer(
    prompt,
    return_tensors="pt"
)["input_ids"]


@torch.inference_mode()
def benchmark(use_cache, max_new_tokens):

    current_input = input_ids.clone()
    past_key_values = None

    generated_tokens = []
    step_latencies = []

    start = time.perf_counter()

    for _ in range(max_new_tokens):

        step_start = time.perf_counter()

        outputs = model(
            input_ids=current_input,
            cache=past_key_values,
            use_cache=use_cache
        )

        next_token = torch.argmax(
            outputs.logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        generated_tokens.append(next_token.item())

        if use_cache:

            past_key_values = outputs.past_key_values
            current_input = next_token

        else:

            current_input = torch.cat(
                [current_input, next_token],
                dim=1
            )

        step_latencies.append(
            time.perf_counter() - step_start
        )

    total_latency = time.perf_counter() - start

    return {
        "tokens": generated_tokens,
        "latency": total_latency,
        "ttft": step_latencies[0],
        "throughput": len(generated_tokens) / total_latency
    }


# Warmup

benchmark(False, 5)
benchmark(True, 5)


# Performance comparison

for budget in [10, 30, 60]:

    uncached_runs = []
    cached_runs = []

    for _ in range(3):

        uncached = benchmark(False, budget)
        cached = benchmark(True, budget)

        uncached_runs.append(uncached["latency"])
        cached_runs.append(cached["latency"])

        if uncached["tokens"] != cached["tokens"]:
            print("Warning: Generated tokens differ")

    uncached_latency = statistics.median(uncached_runs)
    cached_latency = statistics.median(cached_runs)

    print(f"\nToken budget: {budget}")
    print(f"Without cache: {uncached_latency:.3f} s")
    print(f"With cache: {cached_latency:.3f} s")

    print(
        f"Uncached throughput: "
        f"{budget / uncached_latency:.2f} tok/s"
    )

    print(
        f"Cached throughput: "
        f"{budget / cached_latency:.2f} tok/s"
    )

    print(
        f"Speedup: "
        f"{uncached_latency / cached_latency:.2f}x"
    )