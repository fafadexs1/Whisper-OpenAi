"""Exercise actual process spawning and crash recovery without loading model weights."""
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from app import main
from app.jobs import JobStore


def crashing_inference(directory, ready, stop):
    store = JobStore(directory)
    store.recover()
    ready.set()
    while not stop.is_set():
        job = store.claim()
        if not job:
            stop.wait(0.05)
            continue
        if job["attempts"] == 1:
            os._exit(19)  # Simulate an abrupt native inference crash after claiming work.
        store.complete(job, {"text": "Recovered after process crash", "duration_seconds": 180})


class SupervisionTest(unittest.TestCase):
    def test_parent_restarts_crashed_process_and_recovers_same_job(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(main, "DATA_DIR", directory), \
             patch.object(main, "API_KEY", "test-key"), \
             patch.object(main, "run_worker", crashing_inference):
            headers = {"Authorization": "Bearer test-key"}
            with TestClient(main.app) as client:
                submitted = client.post("/v1/jobs", files={"file": ("audio.ogg", b"audio")}, headers=headers)
                self.assertEqual(submitted.status_code, 202)
                job_id = submitted.json()["job_id"]
                deadline = time.monotonic() + 30
                while time.monotonic() < deadline:
                    self.assertEqual(client.get("/live").status_code, 200)
                    job = client.get(f"/v1/jobs/{job_id}", headers=headers).json()
                    if job["status"] == "completed":
                        break
                    time.sleep(0.25)
                self.assertEqual(job["status"], "completed")
                self.assertEqual(job["result"]["text"], "Recovered after process crash")
                self.assertEqual(main.app.state.store.get(job_id)["attempts"], 2)


if __name__ == "__main__":
    unittest.main()
