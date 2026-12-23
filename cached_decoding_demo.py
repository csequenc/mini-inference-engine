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

past_key_values = None
current_input = input_ids
generated_tokens = []

with torch.inference_mode():

    for _ in range(max_new_tokens):

        outputs = model(
            input_ids=current_input,
            past_key_values=past_key_values,
            use_cache=True
        )

        past_key_values = outputs.past_key_values

        next_token = torch.argmax(
            outputs.logits[:, -1, :],
            dim=-1,
            keepdim=True
        )

        generated_tokens.append(next_token.item())

        current_input = next_token

        if next_token.item() == tokenizer.eos_token_id:
            break

print(tokenizer.decode(
    generated_tokens,
    skip_special_tokens=True
))