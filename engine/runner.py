import time
import torch

from threading import Thread
from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TextStreamer,
    TextIteratorStreamer,
    StoppingCriteria,
    StoppingCriteriaList
)
from engine.schemas import (
    InferenceRequest,
    InferenceResponse,
    InferenceMetrics,
    StreamingMetrics
)
from threading import Event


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
    def generate(self,request: InferenceRequest,cancel_event: Event | None = None) -> InferenceResponse:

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
        
        stopping_criteria = StoppingCriteriaList()

        if cancel_event is not None:
            stopping_criteria.append(
                CancellationCriteria(cancel_event)
            )

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=request.max_new_tokens,
            do_sample=False,
            stopping_criteria=stopping_criteria
        )

        generation_end = time.perf_counter()

        input_length = inputs["input_ids"].shape[1]

        generated_tokens = outputs[0, input_length:]

        response = self.tokenizer.decode(
            generated_tokens,
            skip_special_tokens=True
        )

        request_end = time.perf_counter()

        generation_latency = (
            generation_end - generation_start
        )

        total_latency = request_end - request_start

        output_tokens = len(generated_tokens)

        throughput = output_tokens / generation_latency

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
        
        

    def stream_generate(self,request: InferenceRequest,on_complete=None):

        request_start = time.perf_counter()

        first_chunk_time = None
        previous_chunk_time = None
        inter_chunk_latencies = []
        total_chunks = 0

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

            total_chunks += 1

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
            raise RuntimeError(
                "Streaming generation failed"
            ) from errors[0]

        request_end = time.perf_counter()

        metrics = StreamingMetrics(
            request_id=request.request_id,

            time_to_first_chunk=(
                first_chunk_time - request_start
                if first_chunk_time is not None
                else None
            ),

            average_icl=(
                sum(inter_chunk_latencies)/ len(inter_chunk_latencies)
                if inter_chunk_latencies
                else None
            ),

            maximum_icl=(
                max(inter_chunk_latencies)
                if inter_chunk_latencies
                else None
            ),

            total_chunks=total_chunks,

            total_latency=request_end - request_start
        )

        if on_complete is not None:
            on_complete(metrics)
            

class CancellationCriteria(StoppingCriteria):

    def __init__(self, cancel_event: Event):
        self.cancel_event = cancel_event

    def __call__(self, input_ids, scores, **kwargs):
        return self.cancel_event.is_set()