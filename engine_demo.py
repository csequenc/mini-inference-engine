from engine.core import InferenceEngine
from engine.schemas import InferenceRequest

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

prompts = [
    "What is artificial intelligence?",
    "Explain machine learning",
    "What is deep learning?"
]

states = []

for prompt in prompts:

    request = InferenceRequest(
        prompt=prompt,
        max_new_tokens=30
    )

    state = engine.submit(request)

    states.append(state)

while engine.scheduler.waiting_queue:

    response = engine.step()

    print("Response:", response.text)

for state in states:

    print("\nPrompt:", state.request.prompt)
    print("Status:", state.status.value)
    print("Queue latency:", state.start_time - state.arrival_time)
    print("Execution latency:", state.end_time - state.start_time)
    print("Total latency:", state.end_time - state.arrival_time)