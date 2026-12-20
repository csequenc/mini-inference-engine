from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class InferenceRequest:

    prompt: str
    max_new_tokens: int = 50

    request_id: str = field(
        default_factory=lambda: str(uuid4())
    )
    
@dataclass
class InferenceMetrics:
    input_tokens: int
    output_tokens: int
    generation_latency: float
    total_latency: float
    throughput: float


@dataclass
class InferenceResponse:
    request_id: str
    text: str
    metrics: InferenceMetrics