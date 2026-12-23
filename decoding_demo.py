import torch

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

max_new_tokens = 20

input_length = input_ids.shape[1]

with torch.inference_mode():

    for _ in range(max_new_tokens):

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

        if next_token.item() == tokenizer.eos_token_id:
            break

generated_tokens = input_ids[0, input_length:]

print(
    tokenizer.decode(
        generated_tokens,
        skip_special_tokens=True
    )
)