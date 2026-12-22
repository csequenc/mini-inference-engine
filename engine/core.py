from engine.runner import InferenceRunner
from engine.scheduler import Scheduler
from engine.schemas import InferenceRequest


class InferenceEngine:

    def __init__(self, model_name, device="cpu"):

        self.runner = InferenceRunner(model_name, device)

        self.scheduler = Scheduler()
        
    def submit(self, request: InferenceRequest):

        return self.scheduler.submit(request)
    
    def step(self):

        state = self.scheduler.schedule()

        if state is None:
            return None

        try:
            response = self.runner.generate(state.request)

        except Exception:
            self.scheduler.fail(state.request.request_id)
            raise

        self.scheduler.complete(state.request.request_id)

        return response
    
    