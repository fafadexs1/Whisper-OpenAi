"""Durable, bounded, single-consumer queue. No audio or transcript in logs."""
import json
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path


class QueueFull(Exception):
    pass


class JobStore:
    def __init__(self, directory: str):
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "jobs.sqlite3"
        with self.connect() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.execute("""CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, audio_path TEXT NOT NULL,
                audio_bytes INTEGER NOT NULL, options TEXT NOT NULL, result TEXT,
                error TEXT, attempts INTEGER NOT NULL DEFAULT 0,
                created REAL NOT NULL, updated REAL NOT NULL, available REAL NOT NULL
            )""")
            db.execute("CREATE INDEX IF NOT EXISTS jobs_pending ON jobs(status, available, created)")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        try:
            db.execute("PRAGMA synchronous=FULL")
            with db:
                yield db
        finally:
            db.close()

    def get(self, job_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            return dict(row) if row else None

    def submit(self, job_id, audio_path, size, options, *, max_pending=100,
               max_bytes=2 * 1024**3, retry_failed=False):
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            existing = db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if existing and not (retry_failed and existing["status"] == "failed"):
                return dict(existing)
            count, used = db.execute("""SELECT COUNT(*), COALESCE(SUM(audio_bytes),0)
                FROM jobs WHERE status IN ('queued','running')""").fetchone()
            if count >= max_pending or used + size > max_bytes:
                raise QueueFull("Fila de transcricao cheia. Tente novamente em instantes.")
            db.execute("""INSERT OR REPLACE INTO jobs
                (id,status,audio_path,audio_bytes,options,created,updated,available)
                VALUES (?,'queued',?,?,?,?,?,?)""",
                (job_id, str(audio_path), size, json.dumps(options), now, now, now))
        return self.get(job_id)

    def recover(self):
        # Called only when the old inference process is confirmed dead.
        with self.connect() as db:
            exhausted = db.execute("SELECT audio_path FROM jobs WHERE status='running' AND attempts>=3").fetchall()
            db.execute("""UPDATE jobs SET status=CASE WHEN attempts>=3 THEN 'failed' ELSE 'queued' END,
                error=CASE WHEN attempts>=3 THEN 'Processamento interrompido apos tres tentativas.'
                    ELSE 'Processamento interrompido; retomando automaticamente.' END, updated=?, available=?
                WHERE status='running'""", (time.time(), time.time()))
        for row in exhausted:
            Path(row[0]).unlink(missing_ok=True)

    def claim(self):
        now = time.time()
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""SELECT * FROM jobs WHERE status='queued' AND available<=?
                ORDER BY created LIMIT 1""", (now,)).fetchone()
            if not row:
                return None
            db.execute("UPDATE jobs SET status='running',attempts=attempts+1,updated=? WHERE id=?",
                       (now, row["id"]))
            job = dict(row)
            job["attempts"] += 1
            return job

    def complete(self, job, result):
        with self.connect() as db:
            db.execute("UPDATE jobs SET status='completed',result=?,error=NULL,updated=? WHERE id=?",
                       (json.dumps(result), time.time(), job["id"]))
        Path(job["audio_path"]).unlink(missing_ok=True)

    def fail(self, job, error, *, retryable=True):
        retry = retryable and job["attempts"] < 3
        now = time.time()
        with self.connect() as db:
            db.execute("UPDATE jobs SET status=?,error=?,updated=?,available=? WHERE id=?",
                       ("queued" if retry else "failed", error, now,
                        now + 5 * job["attempts"], job["id"]))
        if not retry:
            Path(job["audio_path"]).unlink(missing_ok=True)

    def running_since(self):
        with self.connect() as db:
            row = db.execute("SELECT MIN(updated) FROM jobs WHERE status='running'").fetchone()
            return row[0]

    def cleanup(self, ttl):
        cutoff = time.time() - ttl
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT audio_path FROM jobs WHERE status IN ('completed','failed') AND updated<?",
                              (cutoff,)).fetchall()
            for row in rows:
                Path(row[0]).unlink(missing_ok=True)
            db.execute("DELETE FROM jobs WHERE status IN ('completed','failed') AND updated<?", (cutoff,))
            # Crashes between upload and INSERT can leave an unowned temporary file.
            owned = {row[0] for row in db.execute("SELECT audio_path FROM jobs")}
            for path in self.directory.glob("upload-*"):
                try:
                    if str(path) not in owned and path.stat().st_mtime < time.time() - 86400:
                        path.unlink(missing_ok=True)
                except FileNotFoundError:
                    pass  # Inference completed while cleanup was listing files.


def public_job(job):
    result = json.loads(job["result"]) if job.get("result") else None
    return {
        "job_id": job["id"], "status": job["status"],
        "result": result, "error": job["error"] if job["status"] == "failed" else None,
        "retry_after_seconds": 2,
    }
