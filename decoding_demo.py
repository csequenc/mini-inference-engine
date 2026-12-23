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

with torch.inference_mode():

    outputs = model(
        input_ids=input_ids,
        use_cache=False
    )

    logits = outputs.logits

    next_token_logits = logits[:, -1, :]

    next_token = torch.argmax(
        next_token_logits,
        dim=-1,
        keepdim=True
    )

print("Logits shape:", logits.shape)
print("Next token shape:", next_token.shape)
print("Next token:", tokenizer.decode(next_token[0]))