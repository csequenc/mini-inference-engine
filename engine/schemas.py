from __future__ import annotations
from dataclasses import dataclass, field
from uuid import uuid4
from enum import Enum
import time
from threading import Event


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
    
@dataclass
class StreamingMetrics:
    request_id: str
    time_to_first_chunk: float | None
    average_icl: float | None
    maximum_icl: float | None
    total_chunks: int
    total_latency: float
    
class RequestStatus(str, Enum):

    WAITING = "waiting"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    
@dataclass
class RequestState:
    request: InferenceRequest
    status: RequestStatus = RequestStatus.WAITING
    arrival_time: float = field(default_factory=time.perf_counter)
    start_time: float | None = None
    end_time: float | None = None

    response: InferenceResponse | None = None
    error: Exception | None = None
    
    done_event: Event = field(default_factory=Event)
    cancel_event: Event = field(default_factory=Event)
    
    