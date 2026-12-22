from engine.core import InferenceEngine
from engine.schemas import InferenceRequest

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

engine.start()

states = []

try:
    for i in range(3):

        request = InferenceRequest(
            prompt=f"Explain AI in {i+1} sentences",
            max_new_tokens=30
        )

        states.append(engine.submit(request))

    print("All requests submitted")

finally:
    print("Stopping engine...")
    engine.stop()

for state in states:
    print(state.status.value)

print("Engine stopped")