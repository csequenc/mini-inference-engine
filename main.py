from engine.runner import InferenceRunner
from engine.schemas import InferenceRequest


if __name__ == "__main__":

    runner = InferenceRunner(
        model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
        device="cpu"
    )

    request = InferenceRequest(
        prompt="Explain how AI works.",
        max_new_tokens=30
    )

    result = runner.generate(request)

    print(f"Request ID: {result.request_id}")
    print(f"Response: {result.text}")
    print(f"Input tokens: {result.metrics.input_tokens}")
    print(f"Output tokens: {result.metrics.output_tokens}")
    print(f"Generation latency: {result.metrics.generation_latency:.4f} s")
    print(f"Total latency: {result.metrics.total_latency:.4f} s")
    print(f"Throughput: {result.metrics.throughput:.2f} tokens/s")
    