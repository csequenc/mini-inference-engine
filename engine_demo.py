from engine.core import InferenceEngine

engine = InferenceEngine(
    model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
    device="cpu"
)

print(type(engine))
print(type(engine.runner))
print(type(engine.scheduler))

print(engine.scheduler.waiting_queue)
print(engine.scheduler.requests)