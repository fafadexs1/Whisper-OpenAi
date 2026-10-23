"""Run against the deployed service with a real audio longer than two minutes.

WHISPER_API_KEY must be set in the environment. Prints metrics, never audio/text.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("audio", type=Path)
    parser.add_argument("--url", default=os.getenv("WHISPER_BASE_URL", "http://localhost:8123"))
    parser.add_argument("--timeout", type=int, default=10800)
    args = parser.parse_args()
    key = os.environ["WHISPER_API_KEY"]
    base = args.url.rstrip("/")

    def request(path, data=None, headers=None):
        req = urllib.request.Request(base + path, data=data,
                                     headers={"Authorization": f"Bearer {key}", **(headers or {})})
        with urllib.request.urlopen(req, timeout=60) as response:
            return json.load(response)

    health = request("/health")
    assert health["version"] == "1.2.1", health
    assert health["batch_size"] == 8 and health["device"] == "cpu", health
    boundary = uuid.uuid4().hex
    body = (f'--{boundary}\r\nContent-Disposition: form-data; name="language"\r\n\r\npt\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="scope"\r\n\r\nsmoke\r\n'
            f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="audio{args.audio.suffix}"\r\n'
            'Content-Type: application/octet-stream\r\n\r\n').encode()
    body += args.audio.read_bytes() + f"\r\n--{boundary}--\r\n".encode()
    job = request("/v1/jobs", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    started = time.monotonic()
    polls = 0
    while job["status"] in ("queued", "running"):
        if time.monotonic() - started > args.timeout:
            raise TimeoutError(f"Job is still saved: {job['job_id']}")
        # Health must stay responsive even while the CPU is transcribing.
        request("/health")
        time.sleep(2)
        job = request(f"/v1/jobs/{job['job_id']}")
        polls += 1
    assert job["status"] == "completed", job.get("error")
    result = job["result"]
    assert result["duration_seconds"] > 120, "Use an audio longer than two minutes"
    assert result["text"].strip(), "Empty transcription"
    repeated = request("/v1/jobs", body, {"Content-Type": f"multipart/form-data; boundary={boundary}"})
    assert repeated["job_id"] == job["job_id"] and repeated["status"] == "completed", "Result reuse failed"
    print(json.dumps({"ok": True, "version": health["version"], "batch_size": health["batch_size"],
                      "duration_seconds": result["duration_seconds"],
                      "processing_time_seconds": result["processing_time_seconds"],
                      "wall_seconds": round(time.monotonic() - started, 2), "health_polls": polls,
                      "segments": len(result["segments"]), "characters": len(result["text"])}, indent=2))


if __name__ == "__main__":
    main()
