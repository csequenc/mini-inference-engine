from engine.runner import InferenceRunner
from engine.schemas import InferenceRequest

def display_metrics(metrics):
    print("\n")
    print(metrics)

runner = InferenceRunner(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

max_tokens = [20, 30, 50, 100]

for tokens in max_tokens:
    request = InferenceRequest(
        prompt="Write a short story about a robot learning to love.",
        max_new_tokens=tokens
    )
    for chunk in runner.stream_generate(request,on_complete=display_metrics):
        print(chunk, end="", flush=True)
        
        