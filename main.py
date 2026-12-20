from engine.runner import InferenceRunner


if __name__ == "__main__":

    runner = InferenceRunner(
        model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
        device="cpu"
    )

    prompt = "Explain how artificial intelligence works."

    for budget in [10, 30, 60]:
        print(f"\nToken budget: {budget}")
        response = runner.generate(
            prompt,
            max_new_tokens=budget
        )
        print("Response:", response)