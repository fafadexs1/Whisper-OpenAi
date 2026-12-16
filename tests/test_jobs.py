import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.jobs import JobStore, QueueFull, public_job
from app.worker import run_inference


class DurableJobsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.store = JobStore(self.temp.name)
        self.audio = Path(self.temp.name) / "upload-test.ogg"
        self.audio.write_bytes(b"test-audio")

    def tearDown(self):
        self.temp.cleanup()

    def submit(self, **kwargs):
        return self.store.submit("a" * 64, self.audio, 10, {"language": "pt"}, **kwargs)

    def test_duplicate_submissions_share_one_job(self):
        self.submit()
        job = self.store.claim()
        self.assertEqual(self.submit()["status"], "running")
        self.assertIsNone(self.store.claim())
        self.store.complete(job, {"text": "Audio completo"})
        self.assertEqual(self.submit()["status"], "completed")
        self.assertFalse(self.audio.exists())

    def test_process_restart_recovers_running_job_from_disk(self):
        self.submit()
        self.store.claim()
        restarted = JobStore(self.temp.name)
        restarted.recover()
        job = restarted.claim()
        self.assertEqual(job["attempts"], 2)
        self.assertTrue(self.audio.exists())

    def test_repeated_process_crashes_stop_after_three_attempts(self):
        self.submit()
        for _ in range(3):
            self.assertIsNotNone(self.store.claim())
            self.store.recover()
        self.assertIsNone(self.store.claim())
        self.assertEqual(self.submit()["status"], "failed")

    def test_queue_enforces_count_and_bytes_without_rejecting_duplicate(self):
        self.submit(max_pending=1)
        self.assertEqual(self.submit(max_pending=1)["status"], "queued")
        with self.assertRaises(QueueFull):
            self.store.submit("b" * 64, self.audio, 10, {}, max_pending=1)
        with self.assertRaises(QueueFull):
            self.store.submit("b" * 64, self.audio, 10, {}, max_bytes=15)

    def test_explicit_retry_restarts_failed_job(self):
        self.submit()
        self.store.fail(self.store.claim(), "invalid", retryable=False)
        self.audio.write_bytes(b"test-audio")
        job = self.submit(retry_failed=True)
        self.assertEqual(job["status"], "queued")
        self.assertEqual(job["attempts"], 0)

    def test_retry_preserves_audio_and_uses_backoff(self):
        self.submit()
        job = self.store.claim()
        self.store.fail(job, "temporary")
        self.assertEqual(self.submit()["status"], "queued")
        self.assertTrue(self.audio.exists())
        self.assertIsNone(self.store.claim())

    def test_expired_results_removed_without_losing_queued_audio(self):
        self.submit()
        self.store.cleanup(0)
        self.assertIsNotNone(self.store.get("a" * 64))
        self.store.complete(self.store.claim(), {"text": "result"})
        self.store.cleanup(0)
        self.assertIsNone(self.store.get("a" * 64))

    def test_short_handoff_window_does_not_expire_queued_or_running_jobs(self):
        self.submit()
        self.store.complete(self.store.claim(), {"text": "test"})
        finished = self.store.get("a" * 64)["updated"]
        for key in ("b", "c"):
            path = Path(self.temp.name) / f"upload-{key}.ogg"
            path.write_bytes(b"audio")
            self.store.submit(key * 64, path, 5, {})
        running = self.store.claim()
        with patch("app.jobs.time.time", return_value=finished + 59):
            self.store.cleanup(60)
            self.assertIsNotNone(self.store.get("a" * 64))
        with patch("app.jobs.time.time", return_value=finished + 61):
            self.store.cleanup(60)
        self.assertIsNone(self.store.get("a" * 64))
        self.assertEqual(self.store.get(running["id"])["status"], "running")
        self.assertIsNotNone(self.store.claim())

    def test_status_does_not_expose_audio_path_or_options(self):
        output = public_job(self.submit())
        self.assertNotIn("audio_path", output)
        self.assertNotIn("options", output)

    def test_batch_eight_consumes_every_segment_of_long_audio(self):
        received = {}

        class Pipeline:
            def __init__(self, model):
                pass

            def transcribe(self, path, **kwargs):
                received.update(kwargs)
                segments = (SimpleNamespace(start=i * 30, end=(i + 1) * 30, text=f" parte {i} ") for i in range(6))
                return segments, SimpleNamespace(duration=180, language="pt", language_probability=1.0)

        job = self.submit()
        result = run_inference(object(), Pipeline, job, 8)
        self.assertEqual(received["batch_size"], 8)
        self.assertEqual(result["duration_seconds"], 180)
        self.assertEqual(len(result["segments"]), 6)
        self.assertTrue(result["text"].endswith("parte 5"))


if __name__ == "__main__":
    unittest.main()
