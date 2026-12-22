from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from engine.core import InferenceEngine
from engine.runner import InferenceRunner
from engine.schemas import InferenceRequest
import logging

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

logger = logging.getLogger(__name__)

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(
        default=50,
        ge=1,
        le=256
    )

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.engine = InferenceEngine(
        model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
        device="cpu"
    )

    app.state.engine.start()

    try:
        yield

    finally:
        app.state.engine.stop()
        del app.state.engine


app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    logger.info("Health check requested")
    return {"status": "ok"}


@app.post("/generate")
def generate(body: GenerateRequest):

    request = InferenceRequest(
        prompt=body.prompt,
        max_new_tokens=body.max_new_tokens
    )

    logger.info(
        f"Request received: {request.request_id}"
    )

    try:
        result = app.state.engine.generate(request)

    except Exception:
        logger.exception(
            f"Request failed: {request.request_id}"
        )

        raise HTTPException(
            status_code=500,
            detail={
                "message": "Inference failed",
                "request_id": request.request_id
            }
        )

    logger.info(
        f"Request completed: {request.request_id} | "
        f"Latency: {result.metrics.total_latency:.3f}s | "
        f"Output tokens: {result.metrics.output_tokens}"
    )

    return result

def log_streaming_metrics(metrics):
    logger.info(
        f"Streaming completed: {metrics.request_id} | "
        f"TTFC: {metrics.time_to_first_chunk} | "
        f"Avg ICL: {metrics.average_icl} | "
        f"Chunks: {metrics.total_chunks} | "
        f"Latency: {metrics.total_latency:.3f}s"
    )

@app.post("/generate/stream")
def generate_stream(body: GenerateRequest):

    request = InferenceRequest(
        prompt=body.prompt,
        max_new_tokens=body.max_new_tokens
    )

    logger.info(f"Streaming request received: {request.request_id}")

    return StreamingResponse(
        app.state.runner.stream_generate(
            request,
            on_complete=log_streaming_metrics
        ),
        media_type="text/plain"
    )
    