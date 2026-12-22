from engine.core import InferenceEngine
from engine.schemas import InferenceRequest

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

engine.start()

try:
    request = InferenceRequest(
        prompt="Explain artificial intelligence",
        max_new_tokens=50
    )

    response = engine.generate(request)

    print(response.text)
    print(response.metrics)

finally:
    engine.stop()