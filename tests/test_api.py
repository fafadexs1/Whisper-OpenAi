import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fastapi.testclient import TestClient
from app import main
from app.jobs import JobStore


class JobsApiTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        main.app.state.store = JobStore(self.temp.name)
        main.app.state.ready = SimpleNamespace(is_set=lambda: True)
        self.key = patch.object(main, "API_KEY", "test-key")
        self.key.start()
        # No lifespan here: inference is covered separately without downloading a model.
        self.client = TestClient(main.app)
        self.headers = {"Authorization": "Bearer test-key"}

    def tearDown(self):
        self.client.close()
        self.key.stop()
        self.temp.cleanup()

    def submit(self, content=b"audio", **kwargs):
        return self.client.post("/v1/jobs", files={"file": ("audio.ogg", content, "audio/ogg")},
                                data=kwargs, headers=self.headers)

    def test_submit_returns_immediately_and_duplicate_upload_is_removed(self):
        first = self.submit()
        second = self.submit()
        self.assertEqual(first.status_code, 202)
        self.assertEqual(first.json()["job_id"], second.json()["job_id"])
        self.assertEqual(len(list(Path(self.temp.name).glob("upload-*"))), 1)

    def test_scope_isolates_workspace_jobs(self):
        self.assertNotEqual(self.submit(scope="workspace-a").json()["job_id"],
                            self.submit(scope="workspace-b").json()["job_id"])

    def test_health_and_second_submission_work_while_job_is_running(self):
        job_id = self.submit().json()["job_id"]
        main.app.state.store.claim()
        self.assertEqual(self.client.get("/health").status_code, 200)
        self.assertEqual(self.submit(b"another audio").status_code, 202)
        self.assertEqual(self.client.get(f"/v1/jobs/{job_id}", headers=self.headers).json()["status"], "running")

    def test_auth_required_for_submit_and_result(self):
        self.assertEqual(self.client.post("/v1/jobs").status_code, 401)
        self.assertEqual(self.client.get("/v1/jobs/abc").status_code, 401)
        self.assertEqual(self.client.get("/docs").status_code, 401)

    def test_empty_and_oversize_audio_do_not_leave_files(self):
        self.assertEqual(self.submit(b"").status_code, 422)
        with patch.object(main, "MAX_BYTES", 3):
            self.assertEqual(self.submit(b"large").status_code, 413)
        self.assertEqual(list(Path(self.temp.name).glob("upload-*")), [])

    def test_completed_result_is_reusable_and_health_reports_batch_eight(self):
        self.submit()
        job = main.app.state.store.claim()
        main.app.state.store.complete(job, {"text": "resultado"})
        response = self.submit()
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["result"]["text"], "resultado")
        self.assertEqual(self.client.get("/health").json()["batch_size"], 8)

    def test_queue_full_is_retryable(self):
        with patch.dict("os.environ", {"WHISPER_MAX_PENDING_JOBS": "1"}):
            self.submit()
            response = self.submit(b"second")
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.headers["retry-after"], "10")


if __name__ == "__main__":
    unittest.main()
