import time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer
from engine.schemas import (
    InferenceRequest,
    InferenceResponse,
    InferenceMetrics
)
from threading import Thread



class InferenceRunner:

    def __init__(self, model_name, device="cpu"):
        self.device = torch.device(device)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            model_name
        ).to(self.device)

        self.model.eval()
        
        
    @torch.inference_mode()
    def generate(self, request: InferenceRequest) -> InferenceResponse:

        request_start = time.perf_counter()

        messages = [
            {"role": "user", "content": request.prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device)

        generation_start = time.perf_counter()

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=False
        )

        generation_end = time.perf_counter()

        input_length = inputs["input_ids"].shape[1]
        generated_tokens = outputs[0, input_length:]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        request_end = time.perf_counter()

        generation_latency = generation_end - generation_start
        total_latency = request_end - request_start
        output_tokens = len(generated_tokens)

        throughput = output_tokens / generation_latency

        print(f"Input tokens: {input_length}")
        print(f"Output tokens: {output_tokens}")
        print(f"Generation latency: {generation_latency:.4f} s")
        print(f"Total latency: {total_latency:.4f} s")
        print(f"Throughput: {throughput:.2f} tokens/s")
        metrics = InferenceMetrics(
            input_tokens=input_length,
            output_tokens=output_tokens,
            generation_latency=generation_latency,
            total_latency=total_latency,
            throughput=throughput
        )
        return InferenceResponse(
            request_id=request.request_id,
            text=response,
            metrics=metrics
        )
        
    
    
    def stream_generate(self, request: InferenceRequest):
        
        request_start = time.perf_counter()
        first_chunk_time = None
        previous_chunk_time = None
        inter_chunk_latencies = []

        messages = [
            {"role": "user", "content": request.prompt}
        ]

        inputs = self.tokenizer.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt"
        ).to(self.device)

        streamer = TextIteratorStreamer(
            self.tokenizer,
            skip_prompt=True,
            skip_special_tokens=True
        )

        generation_kwargs = {
            **inputs,
            "max_new_tokens": request.max_new_tokens,
            "do_sample": False,
            "streamer": streamer
        }
        
        errors = []

        @torch.inference_mode()
        def run_generation():
            try:
                self.model.generate(**generation_kwargs)

            except Exception as exc:
                errors.append(exc)
                streamer.end()

        thread = Thread(target=run_generation)
        thread.start()

        for chunk in streamer:

            if not chunk:
                continue

            current_time = time.perf_counter()

            if first_chunk_time is None:
                first_chunk_time = current_time

            if previous_chunk_time is not None:
                latency = current_time - previous_chunk_time
                inter_chunk_latencies.append(latency)

            previous_chunk_time = current_time

            yield chunk

       
       
        thread.join()

        if errors:
            raise RuntimeError("Streaming generation failed") from errors[0]
        
        if first_chunk_time is not None:
            ttfc = first_chunk_time - request_start
        print(f"\nTime to first chunk: {ttfc:.4f}s")
        
        if inter_chunk_latencies:

            avg_icl = (
                sum(inter_chunk_latencies)/ len(inter_chunk_latencies)
            )
        print(f"Average ICL: {avg_icl * 1000:.3f} ms")
        print(f"Maximum ICL: {max(inter_chunk_latencies) * 1000:.3f} ms")
        print(f"Total chunks: {len(inter_chunk_latencies) + 1}")