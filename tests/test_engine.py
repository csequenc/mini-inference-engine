import unittest
import time
from concurrent.futures import ThreadPoolExecutor

from engine.core import InferenceEngine
from engine.schemas import InferenceRequest, RequestStatus


class TestEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):

        cls.engine = InferenceEngine(
            model_name="HuggingFaceTB/SmolLM2-135M-Instruct",
            device="cpu"
        )

        cls.engine.start()

    @classmethod
    def tearDownClass(cls):

        cls.engine.stop()

    def test_single_request(self):

        request = InferenceRequest(
            prompt="What is artificial intelligence?",
            max_new_tokens=20
        )

        response = self.engine.generate(request)

        self.assertEqual(
            response.request_id,
            request.request_id
        )

        self.assertGreater(
            response.metrics.output_tokens,
            0
        )

        self.assertLessEqual(
            response.metrics.output_tokens,
            request.max_new_tokens
        )

    def test_concurrent_requests(self):

        requests = [
            InferenceRequest(
                prompt=f"Explain {topic}",
                max_new_tokens=20
            )
            for topic in [
                "artificial intelligence",
                "machine learning",
                "deep learning"
            ]
        ]

        with ThreadPoolExecutor(max_workers=3) as executor:

            responses = list(
                executor.map(
                    self.engine.generate,
                    requests
                )
            )

        for request, response in zip(
            requests, responses
        ):

            self.assertEqual(
                request.request_id,
                response.request_id
            )

            self.assertGreater(
                response.metrics.output_tokens,
                0
            )

            state = self.engine.scheduler.requests[
                request.request_id
            ]

            self.assertEqual(
                state.status,
                RequestStatus.COMPLETED
            )
            
    def test_running_cancellation(self):

        request = InferenceRequest(
            prompt="Write a very long story about a robot.",
            max_new_tokens=256
        )

        state = self.engine.submit(request)

        deadline = time.perf_counter() + 5

        while state.status == RequestStatus.WAITING:

            if time.perf_counter() >= deadline:
                self.fail("Request did not start")

            time.sleep(0.01)

        self.assertEqual(
            state.status,
            RequestStatus.RUNNING
        )

        accepted = self.engine.scheduler.cancel(
            request.request_id
        )

        self.assertTrue(accepted)

        self.assertTrue(
            state.done_event.wait(timeout=30)
        )

        self.assertEqual(
            state.status,
            RequestStatus.CANCELLED
        )

        self.assertIsNone(state.response)

        # Verify that the worker still works

        next_request = InferenceRequest(
            prompt="What is machine learning?",
            max_new_tokens=20
        )

        response = self.engine.generate(next_request)

        self.assertEqual(
            response.request_id,
            next_request.request_id
        )


    if __name__ == "__main__":
        unittest.main()