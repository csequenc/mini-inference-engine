import unittest

from fastapi.testclient import TestClient
from server import app


class TestServer(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.client = TestClient(app)
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_generate(self):

        response = self.client.post(
            "/generate",
            json={
                "prompt": "What is artificial intelligence?",
                "max_new_tokens": 20
            }
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()

        self.assertIn("request_id", data)
        self.assertIn("text", data)
        self.assertIn("metrics", data)

        self.assertGreater(
            data["metrics"]["output_tokens"], 0
        )

    def test_invalid_request(self):

        response = self.client.post(
            "/generate",
            json={
                "prompt": "Hello",
                "max_new_tokens": 500
            }
        )

        self.assertEqual(response.status_code, 422)


if __name__ == "__main__":
    unittest.main()