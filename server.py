from fastapi import FastAPI
from pydantic import BaseModel, Field
from contextlib import asynccontextmanager
from engine.runner import InferenceRunner
from engine.schemas import InferenceRequest

class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1)
    max_new_tokens: int = Field(
        default=50,
        ge=1,
        le=256
    )

@asynccontextmanager
async def lifespan(app: FastAPI):

    app.state.runner = InferenceRunner(
        model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
        device="cpu"
    )

    yield

    del app.state.runner


app = FastAPI(lifespan=lifespan)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/generate")
def generate(body: GenerateRequest):

    request = InferenceRequest(
        prompt=body.prompt,
        max_new_tokens=body.max_new_tokens
    )

    result = app.state.runner.generate(request)

    return result