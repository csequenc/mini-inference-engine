import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# Model loading

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32
)

model.eval()

print("Model dtype:", next(model.parameters()).dtype)


# Tokenization

prompt = "Artificial intelligence is a field of computer science"

input_ids = tokenizer(
    prompt,
    return_tensors="pt"
)["input_ids"]


# Decoding function

@torch.inference_mode()
def generate(use_cache, max_new_tokens):

    current_input = input_ids.clone()
    past_key_values = None

    generated_tokens = []

    for step in range(max_new_tokens):

        outputs = model(
            input_ids=current_input,
            cache=past_key_values,
            use_cache=use_cache
        )

        logits = outputs.logits[:, -1, :]


        # Inspect logits at step 29

        if step == 28:

            print("\nCache enabled:", use_cache)
            print("Logits dtype:", logits.dtype)

            top_values, top_indices = torch.topk(
                logits[0],
                k=5
            )

            for value, index in zip(
                top_values,
                top_indices
            ):

                print(
                    repr(tokenizer.decode([index.item()])),
                    f"Logit: {value.item():.8f}"
                )

            print(
                "Top-2 margin:",
                (top_values[0] - top_values[1]).item()
            )

            print(
                "Numerous logit:",
                logits[0, 3824].item()
            )

            print(
                "Been logit:",
                logits[0, 719].item()
            )


        # Greedy token selection

        next_token = torch.argmax(
            logits,
            dim=-1,
            keepdim=True
        )

        generated_tokens.append(next_token.item())


        # Cached vs uncached decoding

        if use_cache:

            past_key_values = outputs.past_key_values
            current_input = next_token

        else:

            current_input = torch.cat(
                [current_input, next_token],
                dim=1
            )

    return generated_tokens


# Warmup

generate(False, 5)
generate(True, 5)


# Correctness experiment

budget = 30

uncached = generate(False, budget)
cached = generate(True, budget)


# Compare generated tokens

print("\n" + "=" * 50)
print("FP32 CORRECTNESS COMPARISON")
print("=" * 50)

matching_tokens = sum(
    a == b for a, b in zip(uncached, cached)
)

print(
    f"Matching tokens: {matching_tokens}/{budget}"
)

if uncached == cached:

    print("All generated tokens match.")

else:

    for i, (a, b) in enumerate(
        zip(uncached, cached)
    ):

        if a != b:

            print("First mismatch at step:", i + 1)

            print("Uncached token:", a)
            print("Cached token:", b)

            print("Uncached text:", tokenizer.decode([a]))
            print("Cached text:", tokenizer.decode([b]))

            break


# Display generated text

print("\nUncached generation:")

print(tokenizer.decode(
    uncached,
    skip_special_tokens=True
))

print("\nCached generation:")

print(tokenizer.decode(
    cached,
    skip_special_tokens=True
))