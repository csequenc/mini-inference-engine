from engine.scheduler import Scheduler
from engine.schemas import InferenceRequest

scheduler = Scheduler()

for prompt in ["Request A", "Request B", "Request C"]:

    request = InferenceRequest(prompt=prompt)

    scheduler.submit(request)

print("Waiting requests:", len(scheduler.waiting_queue))

for _ in range(3):

    state = scheduler.schedule()

    print(
        state.request.prompt,
        state.status.value
    )

print("Waiting requests:", len(scheduler.waiting_queue))

print(scheduler.schedule())