from engine.scheduler import Scheduler
from engine.schemas import InferenceRequest

scheduler = Scheduler()

request = InferenceRequest(prompt="What is AI?")

state = scheduler.submit(request)
print(state.status.value)

state = scheduler.schedule()
print(state.status.value)

scheduler.complete(request.request_id)
print(state.status.value)