import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


class InferenceRunner:

    def __init__(self, model_name, device="cpu"):
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name
        ).to(self.device)

        self.model.eval()
        
        
    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 50) -> str:

        messages = [
            {"role": "user", "content": prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device)

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False
        )

        input_length = inputs["input_ids"].shape[1]

        generated_tokens = outputs[0, input_length:]

        return self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )