import time

from engine.core import InferenceEngine
from engine.schemas import InferenceRequest, RequestStatus


engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

engine.start()

try:
    request_a = InferenceRequest(
        prompt="Write a long story about a robot.",
        max_new_tokens=256
    )

    state_a = engine.submit(request_a)

    request_b = InferenceRequest(
        prompt="What is artificial intelligence?",
        max_new_tokens=30
    )

    state_b = engine.submit(request_b)

    time.sleep(0.5)

    print("Status before:", state_a.status)

    accepted = engine.scheduler.cancel(
        request_a.request_id
    )

    print("Cancellation accepted:", accepted)

    assert state_a.done_event.wait(timeout=30)
    assert state_b.done_event.wait(timeout=30)

    print("Request A:", state_a.status)
    print("Request B:", state_b.status)

    assert accepted
    assert state_a.status == RequestStatus.CANCELLED
    assert state_a.response is None
    assert state_b.status == RequestStatus.COMPLETED

    print("Cancellation test passed")

finally:
    engine.stop()