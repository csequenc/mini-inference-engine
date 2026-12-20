from engine.runner import InferenceRunner


if __name__ == "__main__":

    runner = InferenceRunner(
        model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
        device="cpu"
    )

    prompt = ["The capital of India is","The capital of France is",]
    
    for p in prompt:
        print("Prompt:", p)
        print("Response:", runner.generate(p, max_new_tokens=30))

    # response = runner.generate(
    #     prompt,
    #     max_new_tokens=30
    # )

    # print("Prompt:", prompt)
    # print("Response:", response)