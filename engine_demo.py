from engine.core import InferenceEngine
from engine.schemas import InferenceRequest

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

request = InferenceRequest(
    prompt="Explain artificial intelligence",
    max_new_tokens=30
)

state = engine.submit(request)

print("Before execution:", state.status.value)

response = engine.step()

print("After execution:", state.status.value)

print("Response:", response.text)

print("Queue latency:", state.start_time - state.arrival_time)

print("Execution latency:", state.end_time - state.start_time)