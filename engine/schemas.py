from dataclasses import dataclass, field
from uuid import uuid4


@dataclass
class InferenceRequest:

    prompt: str
    max_new_tokens: int = 50

    request_id: str = field(
        default_factory=lambda: str(uuid4())
    )