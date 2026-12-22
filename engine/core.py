from engine.runner import InferenceRunner
from engine.scheduler import Scheduler
from engine.schemas import InferenceRequest


class InferenceEngine:

    def __init__(self, model_name, device="cpu"):

        self.runner = InferenceRunner(model_name, device)

        self.scheduler = Scheduler()