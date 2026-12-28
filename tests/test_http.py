import json
import tempfile
import threading
import unittest
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from castle.policy import MODEL
from castle.server import create_server


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.server = create_server(0, cls.temp.name, MODEL)
        cls.worker = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.worker.start()
        cls.base = f"http://127.0.0.1:{cls.server.server_port}"

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.worker.join()
        cls.temp.cleanup()

    def fetch(self, path, payload=None, **headers):
        body = json.dumps(payload).encode() if payload is not None else None
        return urlopen(
            Request(self.base + path, body, {"Content-Type": "application/json", **headers}), timeout=10
        )

    def test_web_and_local_boundaries(self):
        for p, content in [
            ("/", "text/html"),
            ("/app.js", "text/javascript"),
            ("/art/board/main.jpg", "image/jpeg"),
            ("/api/catalog", "application/json"),
            ("/api/memory", "application/json"),
            ("/api/training", "application/json"),
            ("/training.js", "text/javascript"),
            ("/samples.js", "text/javascript"),
            ("/api/samples", "application/json"),
        ]:
            with self.fetch(p) as response:
                self.assertEqual(response.headers.get_content_type(), content)
                self.assertTrue(response.read())
        for p, headers, status in [
            ("/../castle/server.py", {}, 404),
            ("/api/bga/login", {"Origin": "https://example.com"}, 403),
            ("/api/bga/login", {"Host": "example.com"}, 403),
        ]:
            with self.assertRaises(HTTPError) as failure:
                self.fetch(p, **headers)
            self.assertEqual(failure.exception.code, status)
            failure.exception.close()
        with self.assertRaises(HTTPError) as failure:
            self.fetch("/api/setup", {"seed": 42, "hand": 19})
        self.assertEqual(failure.exception.code, 400)
        failure.exception.close()

    def test_offline_exchange(self):
        with self.fetch("/api/samples", {"enabled": False}) as response:
            self.assertFalse(json.load(response)["enabled"])
        with self.fetch("/api/samples", {"enabled": True}) as response:
            self.assertTrue(json.load(response)["enabled"])
        with self.fetch("/api/samples/export") as response:
            self.assertEqual(response.headers.get_content_type(), "application/gzip")
            package = response.read()
        with urlopen(Request(self.base + "/api/samples/merge", package), timeout=10) as response:
            self.assertEqual(json.load(response)["changed"], 0)
        with self.assertRaises(HTTPError) as failure:
            urlopen(Request(self.base + "/api/samples/merge", package[:-3]), timeout=10)
        self.assertEqual(failure.exception.code, 400)
        failure.exception.close()

    def test_search_stream_and_stop_from_second_connection(self):
        with self.fetch("/api/setup", {"seed": 42, "hand": 13}) as response:
            position = json.load(response)
        job = {"revision": position["revision"], "path": [], "id": "http-stop", "policy": "model"}
        with self.fetch("/api/search", job) as response:
            self.assertEqual(response.headers.get_content_type(), "application/x-ndjson")
            first = json.loads(response.readline())
            self.assertEqual(first["status"], "running")
            with self.fetch("/api/search/stop", job) as stop:
                self.assertEqual(stop.status, 204)
            end = [json.loads(line) for line in response][-1]
            self.assertEqual(end["status"], "stopped")
        with self.fetch("/api/tree", job) as response:
            tree = json.load(response)
        self.assertEqual(tree["rootSamples"], end["completed"])
        job.update(actions=[x["id"] for x in tree["actions"][:2]], samples=2)
        with self.fetch("/api/compare", job) as response:
            last = [json.loads(line) for line in response][-1]
            self.assertEqual(last["status"], "complete")
            self.assertEqual(last["completed"], 4)
            self.assertEqual(last["iterations"], end["completed"] + 4)
