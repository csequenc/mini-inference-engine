from engine.runner import InferenceRunner
from engine.schemas import InferenceRequest

runner = InferenceRunner(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

request = InferenceRequest(
    prompt="Explain how artificial intelligence works in detail.",
    max_new_tokens=100
)

for chunk in runner.stream_generate(request):
    print(chunk, end="", flush=True)