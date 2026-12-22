import time
from collections import deque

from engine.schemas import (
    InferenceRequest,
    RequestState,
    RequestStatus
)
from threading import Lock

class Scheduler:

    def __init__(self):

        self.waiting_queue = deque()

        self.requests = {}
        
        self.lock = Lock()  

    def submit(self, request: InferenceRequest):

        with self.lock:
            
            if request.request_id in self.requests:
                raise ValueError("Duplicate request ID")

            state = RequestState(request=request)

            self.requests[request.request_id] = state

            self.waiting_queue.append(request.request_id)

            return state

    
    def schedule(self):

        with self.lock:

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

            state.status = RequestStatus.COMPLETED

            state.end_time = time.perf_counter()


    
    def fail(self, request_id: str):

        with self.lock:
            state = self.requests[request_id]

            if state.status != RequestStatus.RUNNING:
                raise ValueError("Request is not running")

            state.status = RequestStatus.FAILED

            state.end_time = time.perf_counter()