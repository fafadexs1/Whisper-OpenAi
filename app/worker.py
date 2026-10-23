"""Model inference runs in a child process, leaving HTTP and health checks responsive."""
import json
import logging
import os
import time

from .jobs import JobStore

logger = logging.getLogger("whisper-worker")


def run_inference(model, pipeline_class, job, batch_size):
    options = json.loads(job["options"])
    started = time.monotonic()
    # A pipeline has request-specific timestamp state; never share it between jobs.
    pipeline = pipeline_class(model=model)
    segments, info = pipeline.transcribe(
        job["audio_path"], batch_size=batch_size, **options,
    )
    materialized = [{"id": i, "start": round(seg.start, 3), "end": round(seg.end, 3),
                     "text": seg.text.strip()} for i, seg in enumerate(segments)]
    text = " ".join(seg["text"] for seg in materialized).strip()
    if not text:
        raise ValueError("Nao foi detectada fala no audio.")
    return {
        "request_id": job["id"], "text": text, "segments": materialized,
        "duration_seconds": round(info.duration, 3),
        "language": info.language, "language_probability": info.language_probability,
        "processing_time_seconds": round(time.monotonic() - started, 3),
    }


def run_worker(directory, ready, stop):
    from faster_whisper import WhisperModel, BatchedInferencePipeline

    store = JobStore(directory)
    store.recover()
    model = WhisperModel(
        os.getenv("WHISPER_MODEL", "turbo"), device="cpu", compute_type="int8",
        cpu_threads=int(os.getenv("WHISPER_CPU_THREADS", "6")), num_workers=1,
    )
    batch_size = int(os.getenv("WHISPER_BATCH_SIZE", "8"))
    ready.set()
    while not stop.is_set():
        job = store.claim()
        if not job:
            stop.wait(0.5)
            continue
        try:
            result = run_inference(model, BatchedInferencePipeline, job, batch_size)
            store.complete(job, result)
            logger.info("job=%s completed duration=%.2fs processing=%.2fs batch=%s",
                        job["id"], result["duration_seconds"], result["processing_time_seconds"], batch_size)
        except Exception as error:
            logger.exception("job=%s attempt=%s failed", job["id"], job["attempts"])
            store.fail(job, "Audio invalido ou sem fala." if isinstance(error, ValueError)
                       else "Falha no processamento do audio.", retryable=not isinstance(error, ValueError))
