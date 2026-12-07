from __future__ import annotations

import json
import sqlite3
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator

from .common import utc_now
from .schema import AssetSpec, Review


class Conflict(ValueError):
    pass


class Store:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connection() as db:
            db.execute("PRAGMA journal_mode=WAL")
            db.executescript("""
                CREATE TABLE IF NOT EXISTS jobs (
                    id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    spec TEXT NOT NULL,
                    attempts INTEGER NOT NULL DEFAULT 0,
                    progress INTEGER NOT NULL DEFAULT 0,
                    error TEXT,
                    result TEXT,
                    review TEXT,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                );
                CREATE INDEX IF NOT EXISTS jobs_queue ON jobs(status, created_at);
                CREATE TABLE IF NOT EXISTS events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT,
                    job_id TEXT NOT NULL REFERENCES jobs(id),
                    at TEXT NOT NULL,
                    kind TEXT NOT NULL,
                    detail TEXT NOT NULL
                );
            """)

    @contextmanager
    def connection(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        db.execute("PRAGMA busy_timeout=30000")
        db.execute("PRAGMA synchronous=FULL")
        try:
            yield db
        except BaseException:
            if db.in_transaction:
                db.rollback()
            raise
        finally:
            db.close()

    @staticmethod
    def _unpack(row: sqlite3.Row | None) -> dict[str, Any] | None:
        if row is None:
            return None
        item = dict(row)
        for field in ("spec", "result", "review"):
            item[field] = json.loads(item[field]) if item[field] else None
        return item

    @staticmethod
    def _event(db, job_id: str, kind: str, detail: Any) -> None:
        db.execute("INSERT INTO events(job_id,at,kind,detail) VALUES(?,?,?,?)",
                   (job_id, utc_now(), kind, json.dumps(detail, ensure_ascii=False)))

    def enqueue(self, specs: list[AssetSpec], max_pending: int = 200) -> list[str]:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            pending = db.execute("SELECT COUNT(*) FROM jobs WHERE status IN ('queued','running')").fetchone()[0]
            if pending + len(specs) > max_pending:
                raise Conflict(f"Pending queue limit ({max_pending}) exceeded")
            ids = []
            for spec in specs:
                if spec.renderer == "recolor":
                    source = db.execute("SELECT status FROM jobs WHERE id=?", (spec.source_job_id,)).fetchone()
                    if source is None or source["status"] != "approved":
                        raise Conflict("Recolor source must be an approved job")
                job_id, now = uuid.uuid4().hex, utc_now()
                db.execute("INSERT INTO jobs(id,status,spec,created_at,updated_at) VALUES(?,?,?,?,?)",
                           (job_id, "queued", spec.model_dump_json(), now, now))
                self._event(db, job_id, "queued", {"seed": spec.seed})
                ids.append(job_id)
            db.commit()
            return ids

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self.connection() as db:
            return self._unpack(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())

    def list(self, limit: int = 100, offset: int = 0) -> list[dict[str, Any]]:
        with self.connection() as db:
            rows = db.execute("SELECT * FROM jobs ORDER BY created_at DESC,id DESC LIMIT ? OFFSET ?", (limit, offset)).fetchall()
            return [self._unpack(row) for row in rows]

    def counts(self) -> dict[str, int]:
        with self.connection() as db:
            return dict(db.execute("SELECT status,COUNT(*) FROM jobs GROUP BY status").fetchall())

    def events(self, job_id: str) -> list[dict[str, Any]]:
        with self.connection() as db:
            return [dict(row) for row in db.execute("SELECT * FROM events WHERE job_id=? ORDER BY seq", (job_id,))]

    def recover(self, max_attempts: int) -> int:
        """Call only while holding WorkerLock: no live worker may own these jobs."""
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            rows = db.execute("SELECT id,attempts FROM jobs WHERE status='running'").fetchall()
            for row in rows:
                state = "queued" if row["attempts"] < max_attempts else "failed"
                db.execute("UPDATE jobs SET status=?,progress=0,error=?,updated_at=? WHERE id=?",
                           (state, "Worker stopped during previous attempt", utc_now(), row["id"]))
                self._event(db, row["id"], "recovered", {"status": state})
            db.commit()
            return len(rows)

    def claim(self) -> dict[str, Any] | None:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at,id LIMIT 1").fetchone()
            if row is None:
                db.commit()
                return None
            db.execute("UPDATE jobs SET status='running',attempts=attempts+1,progress=0,error=NULL,updated_at=? WHERE id=?",
                       (utc_now(), row["id"]))
            self._event(db, row["id"], "started", {})
            item = self._unpack(db.execute("SELECT * FROM jobs WHERE id=?", (row["id"],)).fetchone())
            db.commit()
            return item

    def progress(self, job_id: str, percent: int) -> None:
        with self.connection() as db:
            db.execute("UPDATE jobs SET progress=?,updated_at=? WHERE id=? AND status='running'",
                       (min(99, max(0, percent)), utc_now(), job_id))

    def complete(self, job_id: str, result: dict[str, Any]) -> None:
        state = "ready_for_review" if result["qa"]["passed"] else "qa_failed"
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            cur = db.execute("UPDATE jobs SET status=?,progress=100,result=?,error=NULL,updated_at=? WHERE id=? AND status='running'",
                             (state, json.dumps(result, allow_nan=False), utc_now(), job_id))
            if cur.rowcount != 1:
                raise Conflict("Job is no longer running")
            self._event(db, job_id, state, result["qa"])
            db.commit()

    def fail(self, job_id: str, error: str, max_attempts: int, retryable: bool = True) -> None:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("SELECT attempts FROM jobs WHERE id=? AND status='running'", (job_id,)).fetchone()
            if row:
                state = "queued" if retryable and row["attempts"] < max_attempts else "failed"
                db.execute("UPDATE jobs SET status=?,error=?,progress=0,updated_at=? WHERE id=?",
                           (state, error[:4000], utc_now(), job_id))
                self._event(db, job_id, "attempt_failed", {"error": error[:4000], "next_status": state})
            db.commit()

    def review(self, job_id: str, review: Review) -> dict[str, Any]:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            job = self._unpack(db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone())
            if job is None:
                raise KeyError(job_id)
            if job["status"] not in {"ready_for_review", "qa_failed"}:
                raise Conflict("Only unreviewed completed jobs can be reviewed")
            if review.decision == "approved":
                if job["status"] != "ready_for_review" or not job["result"]["qa"]["passed"]:
                    raise Conflict("Failed technical QA cannot be overridden in V1")
                if not job["result"]["provenance"].get("production_eligible", False):
                    raise Conflict("Demo / unregistered output cannot be approved for production")
            record = {**review.model_dump(), "reviewed_at": utc_now()}
            db.execute("UPDATE jobs SET status=?,review=?,updated_at=? WHERE id=?",
                       (review.decision, json.dumps(record), utc_now(), job_id))
            self._event(db, job_id, review.decision, record)
            db.commit()
        return self.get(job_id)

    def cancel(self, job_id: str) -> None:
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            cur = db.execute("UPDATE jobs SET status='cancelled',updated_at=? WHERE id=? AND status='queued'", (utc_now(), job_id))
            if cur.rowcount != 1:
                raise Conflict("Only queued jobs can be cancelled")
            self._event(db, job_id, "cancelled", {})
            db.commit()

    def recent_fingerprints(self, game_id: str, exclude: str) -> list[dict[str, Any]]:
        # Bounded heuristic search, NOT a full duplicate / copyright database.
        with self.connection() as db:
            rows = db.execute("SELECT id,spec,result FROM jobs WHERE id<>? AND status IN ('approved','ready_for_review') ORDER BY created_at DESC LIMIT 1000", (exclude,)).fetchall()
            result = []
            for row in rows:
                spec, data = json.loads(row["spec"]), json.loads(row["result"])
                if spec["game_id"] == game_id:
                    result.append({"job_id": row["id"], **data["fingerprint"]})
            return result
