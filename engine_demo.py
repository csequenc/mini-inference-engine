import time

from engine.core import InferenceEngine
from engine.schemas import InferenceRequest

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

engine.start()

try:
    for i in range(3):

        request = InferenceRequest(
            prompt=f"Explain artificial intelligence in {i+1} sentences",
            max_new_tokens=50
        )

        engine.submit(request)

        print("Submitted:", request.request_id)

    for i in range(15):

        print("Main thread working:", i)

        time.sleep(1)

finally:
    engine.stop()

print("Engine stopped")