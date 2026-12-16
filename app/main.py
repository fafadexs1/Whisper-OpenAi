import asyncio
import hashlib
import hmac
import json
import logging
import multiprocessing
import os
import tempfile
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from .jobs import JobStore, QueueFull, public_job
from .worker import run_worker

logging.basicConfig(level=logging.INFO)
DATA_DIR = os.getenv("WHISPER_DATA_DIR", "/data")
API_KEY = os.getenv("WHISPER_API_KEY", "")
MAX_BYTES = int(os.getenv("MAX_FILE_SIZE_MB", "100")) * 1024**2
# Keep a brief handoff window for polling and transient network failures.
TTL = max(5, min(60, int(os.getenv("WHISPER_RESULT_TTL_SECONDS", "60"))))
JOB_TIMEOUT = int(os.getenv("WHISPER_JOB_TIMEOUT_SECONDS", "7200"))


@asynccontextmanager
async def lifespan(app):
    if not API_KEY:
        raise RuntimeError("WHISPER_API_KEY e obrigatoria.")
    store = JobStore(str(Path(DATA_DIR).resolve()))
    store.cleanup(TTL)
    app.state.store = store
    context = multiprocessing.get_context("spawn")
    ready, stop = context.Event(), context.Event()
    app.state.ready = ready
    process = None

    async def supervise():
        nonlocal process
        last_cleanup = time.monotonic()
        while True:
            if process is None or not process.is_alive():
                if process is not None:
                    process.join(timeout=1)
                    await asyncio.sleep(5)
                ready.clear()
                process = context.Process(target=run_worker, args=(str(store.directory), ready, stop), daemon=True)
                process.start()
            started = store.running_since()
            if started and time.time() - started > JOB_TIMEOUT:
                logging.error("Inference exceeded processing limit; restarting worker")
                ready.clear()
                process.terminate()
                await asyncio.to_thread(process.join, 10)
                if process.is_alive():
                    process.kill()
                    await asyncio.to_thread(process.join, 5)
            if time.monotonic() - last_cleanup >= 5:
                store.cleanup(TTL)
                last_cleanup = time.monotonic()
            await asyncio.sleep(1)

    monitor = asyncio.create_task(supervise())
    try:
        yield
    finally:
        monitor.cancel()
        with suppress(asyncio.CancelledError):
            await monitor
        stop.set()
        if process is not None:
            await asyncio.to_thread(process.join, 3)
            if process.is_alive():
                process.terminate()
                await asyncio.to_thread(process.join, 10)


app = FastAPI(title="Dialogy faster-whisper", version="1.2.1", lifespan=lifespan)


@app.middleware("http")
async def authenticate(request: Request, call_next):
    if request.url.path not in ("/", "/health", "/live"):
        if not API_KEY or not hmac.compare_digest(request.headers.get("Authorization", "").encode(), f"Bearer {API_KEY}".encode()):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
    return await call_next(request)


@app.get("/")
async def root():
    return {"service": "Dialogy faster-whisper", "version": "1.2.1"}


@app.get("/live")
async def live():
    return {"status": "alive"}


@app.get("/health")
async def health():
    ready = app.state.ready.is_set()
    return JSONResponse({"status": "healthy" if ready else "loading", "version": "1.2.1",
                         "model": os.getenv("WHISPER_MODEL", "turbo"), "device": "cpu",
                         "compute_type": "int8", "batch_size": int(os.getenv("WHISPER_BATCH_SIZE", "8"))},
                        status_code=200 if ready else 503)


@app.post("/v1/jobs")
async def submit(
    file: UploadFile = File(...), language: Optional[str] = Form("pt"),
    task: str = Form("transcribe"), vad_filter: bool = Form(True),
    beam_size: int = Form(5, ge=1, le=5), initial_prompt: Optional[str] = Form(None),
    word_timestamps: bool = Form(False), scope: str = Form("", max_length=256),
    retry_failed: bool = Form(False),
):
    if task not in ("transcribe", "translate"):
        raise HTTPException(422, "Invalid task")
    options = {"language": language or None, "task": task, "vad_filter": vad_filter,
               "beam_size": beam_size, "initial_prompt": initial_prompt, "word_timestamps": word_timestamps}
    digest = hashlib.sha256(json.dumps({"options": options, "scope": scope,
                                      "model": os.getenv("WHISPER_MODEL", "turbo"),
                                      "engine": "1.2.1"}, sort_keys=True).encode())
    store = app.state.store
    suffix = Path(file.filename or "audio.ogg").suffix[:12]
    size = 0
    with tempfile.NamedTemporaryFile(prefix="upload-", suffix=suffix, dir=store.directory, delete=False) as target:
        path = Path(target.name)
        try:
            while chunk := await file.read(1024**2):
                size += len(chunk)
                if size > MAX_BYTES:
                    raise HTTPException(413, "Audio exceeds configured size limit")
                digest.update(chunk)
                target.write(chunk)
            target.flush()
            os.fsync(target.fileno())
        except BaseException:
            target.close()
            path.unlink(missing_ok=True)
            raise
    try:
        if size == 0:
            raise HTTPException(422, "Empty audio")
        job = store.submit(digest.hexdigest(), path, size, options,
                           max_pending=int(os.getenv("WHISPER_MAX_PENDING_JOBS", "100")),
                           max_bytes=int(os.getenv("WHISPER_MAX_QUEUE_BYTES", str(512 * 1024**2))),
                           retry_failed=retry_failed)
        if job["audio_path"] != str(path):
            path.unlink(missing_ok=True)
        return JSONResponse(public_job(job), status_code=200 if job["status"] == "completed" else 202)
    except BaseException as error:
        path.unlink(missing_ok=True)
        if isinstance(error, QueueFull):
            raise HTTPException(503, str(error), headers={"Retry-After": "10"}) from error
        raise


@app.get("/v1/jobs/{job_id}")
async def status(job_id: str):
    job = app.state.store.get(job_id)
    if not job:
        raise HTTPException(404, "Transcription job not found")
    return JSONResponse(public_job(job), headers={"Cache-Control": "no-store"})


# Compatible with existing callers. New Dialogy clients use short job requests.
@app.post("/v1/transcribe")
async def transcribe(file: UploadFile = File(...), language: Optional[str] = Form("pt"),
                     task: str = Form("transcribe"), vad_filter: bool = Form(True),
                     beam_size: int = Form(5, ge=1, le=5)):
    response = await submit(file=file, language=language, task=task, vad_filter=vad_filter,
                            beam_size=beam_size, initial_prompt=None, word_timestamps=False,
                            scope="legacy", retry_failed=True)
    job_id = json.loads(response.body)["job_id"]
    while True:
        job = app.state.store.get(job_id)
        if job["status"] == "completed":
            return json.loads(job["result"])
        if job["status"] == "failed":
            raise HTTPException(422, job["error"])
        await asyncio.sleep(1)
