import unittest

from engine.scheduler import Scheduler
from engine.schemas import InferenceRequest, RequestStatus


class TestScheduler(unittest.TestCase):

    def setUp(self):
        self.scheduler = Scheduler()

    def test_submit_request(self):

        request = InferenceRequest(prompt="Hello")

        state = self.scheduler.submit(request)

        self.assertEqual(
            state.status,
            RequestStatus.WAITING
        )

        self.assertIn(
            request.request_id,
            self.scheduler.waiting_queue
        )

    def test_fifo_scheduling(self):

        request_a = InferenceRequest(prompt="A")
        request_b = InferenceRequest(prompt="B")

        self.scheduler.submit(request_a)
        self.scheduler.submit(request_b)

        first = self.scheduler.schedule()
        second = self.scheduler.schedule()

        self.assertEqual(
            first.request.request_id,
            request_a.request_id
        )

        self.assertEqual(
            second.request.request_id,
            request_b.request_id
        )

    def test_request_completion(self):

        request = InferenceRequest(prompt="Hello")

        state = self.scheduler.submit(request)

        self.scheduler.schedule()
        self.scheduler.complete(request.request_id)

        self.assertEqual(
            state.status,
            RequestStatus.COMPLETED
        )

        self.assertIsNotNone(state.end_time)

    def test_empty_queue(self):

        state = self.scheduler.schedule()

        self.assertIsNone(state)

    def test_duplicate_request(self):

        request = InferenceRequest(prompt="Hello")

        self.scheduler.submit(request)

        with self.assertRaises(ValueError):
            self.scheduler.submit(request)

    def test_queued_cancellation(self):

        request = InferenceRequest(prompt="Hello")

        state = self.scheduler.submit(request)

        accepted = self.scheduler.cancel(
            request.request_id
        )

        self.assertTrue(accepted)

        self.assertEqual(
            state.status,
            RequestStatus.CANCELLED
        )

        self.assertNotIn(
            request.request_id,
            self.scheduler.waiting_queue
        )

        self.assertTrue(state.done_event.is_set())

    def test_closed_scheduler(self):

        self.scheduler.close()

        request = InferenceRequest(prompt="Hello")

        with self.assertRaises(RuntimeError):
            self.scheduler.submit(request)


if __name__ == "__main__":
    unittest.main()