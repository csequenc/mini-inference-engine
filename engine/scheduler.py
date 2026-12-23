import time
from collections import deque

from engine.schemas import (
    InferenceRequest,
    RequestState,
    RequestStatus
)
from threading import Lock, Condition

class Scheduler:

    def __init__(self):

        self.waiting_queue = deque()

        self.requests = {}
        
        self.lock = Lock()  
        
        self.condition = Condition(self.lock)
        
        self.closed = False
        

    def submit(self, request: InferenceRequest):

        with self.condition:
            
            if self.closed:
                raise RuntimeError("Scheduler is closed")
            
            if request.request_id in self.requests:
                raise ValueError("Duplicate request ID")

            state = RequestState(request=request)

            self.requests[request.request_id] = state

            self.waiting_queue.append(request.request_id)
            
            self.condition.notify()

            return state

    
    def schedule(self, block=False):

        with self.condition:

            while block and not self.waiting_queue and not self.closed:

                self.condition.wait()

            if not self.waiting_queue:
                return None

            request_id = self.waiting_queue.popleft()

            state = self.requests[request_id]

            state.status = RequestStatus.RUNNING

            state.start_time = time.perf_counter()

            return state
    

    
    def complete(self, request_id: str):

        with self.lock:

            state = self.requests[request_id]

            if state.status != RequestStatus.RUNNING:
                raise ValueError("Request is not running")

            if state.cancel_event.is_set():
                state.status = RequestStatus.CANCELLED
                state.response = None

            else:
                state.status = RequestStatus.COMPLETED

            state.end_time = time.perf_counter()


    
    def fail(self, request_id: str):

        with self.lock:
            state = self.requests[request_id]

            if state.status != RequestStatus.RUNNING:
                raise ValueError("Request is not running")

            state.status = RequestStatus.FAILED

            state.end_time = time.perf_counter()
            
    
    def close(self):

        with self.condition:

            self.closed = True

            self.condition.notify_all()
            
    
    
    def cancel(self, request_id: str) -> bool:

        with self.lock:

            state = self.requests.get(request_id)

            if state is None:
                return False

            if state.status == RequestStatus.WAITING:

                self.waiting_queue.remove(request_id)

                state.status = RequestStatus.CANCELLED
                state.end_time = time.perf_counter()

                state.cancel_event.set()
                state.done_event.set()

                return True

            if state.status == RequestStatus.RUNNING:

                state.cancel_event.set()

                return True

            return False