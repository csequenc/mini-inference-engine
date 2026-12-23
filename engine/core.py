from engine.runner import InferenceRunner
from engine.scheduler import Scheduler
from engine.schemas import InferenceRequest, RequestStatus
import time
from threading import Thread


class InferenceEngine:

    def __init__(self, model_name, device="cpu"):

        self.runner = InferenceRunner(model_name, device)

        self.scheduler = Scheduler()
        
        self.running = False
        self.worker = None
        
    
    
    def submit(self, request: InferenceRequest):

        return self.scheduler.submit(request)
    
    
    
    def step(self,block=False):

        state = self.scheduler.schedule(block=block)

        if state is None:
            return None

        try:
            response = self.runner.generate(
            state.request,
            cancel_event=state.cancel_event
        )
            state.response = response

            self.scheduler.complete(state.request.request_id)

            if state.status == RequestStatus.CANCELLED:
                print("Cancelled:", state.request.request_id)

            return state

        except Exception as exc:

            state.error = exc

            self.scheduler.fail(state.request.request_id)

            raise

        finally:
            state.done_event.set()
    
    
    def _worker_loop(self):

        while True:

            try:
                state = self.step(block=True)

            except Exception as exc:
                print("Request failed:", exc)
                continue

            if state is None:
                break

            if state.status == RequestStatus.COMPLETED:
                print("Completed:", state.request.request_id)
                
    
    
    def start(self):

        if self.running:
            return

        self.running = True

        self.worker = Thread(
            target=self._worker_loop
        )

        self.worker.start()
        
    
    def stop(self):

        self.running = False
        
        self.scheduler.close()

        if self.worker is not None:
            self.worker.join()
            
    
    
    def generate(self, request, timeout=30):

        if not self.running:
            raise RuntimeError("Engine is not running")

        state = self.submit(request)

        finished = state.done_event.wait(timeout=timeout)

        if not finished:
            raise TimeoutError("Request timed out")

        if state.status == RequestStatus.CANCELLED:
            raise RuntimeError("Request was cancelled")

        if state.error is not None:
            raise state.error

        return state.response
    
    