import torch

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM
)


# Model loading

model_name = "HuggingFaceTB/SmolLM2-135M-Instruct"

tokenizer = AutoTokenizer.from_pretrained(model_name)

model = AutoModelForCausalLM.from_pretrained(
    model_name
)

model.eval()


# Model configuration

print("Layers:", model.config.num_hidden_layers)
print("Query heads:", model.config.num_attention_heads)
print("KV heads:", model.config.num_key_value_heads)
print("Hidden size:", model.config.hidden_size)


# Tokenization

prompt = "The capital of India is"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
)

input_ids = inputs["input_ids"]

print("Prompt shape:", input_ids.shape)


# Initialize decoding

max_new_tokens = 5

past_key_values = None
current_input = input_ids
generated_tokens = []


# Autoregressive decoding with KV cache

with torch.inference_mode():

    for step in range(max_new_tokens):

        outputs = model(
            input_ids=current_input,
            cache=past_key_values,
            use_cache=True
        )

        past_key_values = outputs.past_key_values


        # Inspect first layer cache

        keys = past_key_values.layers[0].keys
        values = past_key_values.layers[0].values

        print(f"\nStep {step + 1}")
        print("Input shape:", current_input.shape)
        print("Key shape:", keys.shape)
        print("Value shape:", values.shape)


        # Calculate total KV cache memory

        cache_bytes = 0

        cache_bytes = 0

        for layer in past_key_values.layers:

            keys = layer.keys
            values = layer.values

            cache_bytes += keys.numel() * keys.element_size()
            cache_bytes += values.numel() * values.element_size()

        print(
            f"KV cache: {cache_bytes / 1024:.2f} KiB"
        )


        # Greedy token selection

        next_token = torch.argmax(
            outputs.logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        generated_tokens.append(next_token.item())


        # Prepare next decoding iteration

        current_input = next_token

        if next_token.item() == tokenizer.eos_token_id:
            break


# Decode generated tokens

response = tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
)

print("\nGenerated text:", response)
print("Output tokens:", len(generated_tokens))