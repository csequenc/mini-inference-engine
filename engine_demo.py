import time
from threading import Thread

from engine.core import InferenceEngine
from engine.schemas import InferenceRequest

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

engine.start()


def simulate_user(user_id, prompt):

    request = InferenceRequest(
        prompt=prompt,
        max_new_tokens=30
    )

    start = time.perf_counter()

    print(f"User {user_id}: Request submitted")

    try:
        response = engine.generate(request)

        latency = time.perf_counter() - start

        assert response.request_id == request.request_id

        print(f"User {user_id}: {response.text}")
        print(f"User {user_id}: Latency {latency:.2f}s")

    except Exception as exc:
        print(f"User {user_id}: Failed - {exc}")


threads = [
    Thread(
        target=simulate_user,
        args=(1, "What is artificial intelligence?")
    ),
    Thread(
        target=simulate_user,
        args=(2, "What is machine learning?")
    ),
    Thread(
        target=simulate_user,
        args=(3, "What is deep learning?")
    )
]

try:
    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

finally:
    engine.stop()