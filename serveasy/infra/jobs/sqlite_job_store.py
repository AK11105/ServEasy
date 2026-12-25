import asyncio
import json
import sqlite3
import threading
from pathlib import Path
from datetime import datetime, timezone
from uuid import UUID
from typing import Any, Optional

from serveasy.domain.jobs import Job, JobStatus, JobStore

_CURRENT_SCHEMA_VERSION = 2

_DDL = """
CREATE TABLE IF NOT EXISTS jobs (
    id TEXT PRIMARY KEY,
    model_name TEXT NOT NULL,
    model_version TEXT NOT NULL,
    payload TEXT NOT NULL,
    status TEXT NOT NULL,
    device TEXT NOT NULL,
    created_at TEXT NOT NULL,
    started_at TEXT,
    finished_at TEXT,
    result TEXT,
    error_type TEXT,
    error_message TEXT,
    tenant_id TEXT
);
CREATE TABLE IF NOT EXISTS schema_version (
    version INTEGER NOT NULL
);
"""


class SQLiteJobStore(JobStore):
    """
    SQLite-backed job store with an async interface.

    Sync SQLite operations are offloaded to a thread-pool executor so they
    never block the event loop.
    """

    def __init__(self, db_path: str = "instance/jobs.db"):
        self._db_path = db_path
        if db_path != ":memory:":
            # Relative to the working directory; create the folder on first use.
            Path(db_path).expanduser().parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        # One connection for the life of the store. Every access already holds self._lock, and opening a
        # new connection (plus two PRAGMAs) per write cost about 25 ms each on Windows: three per /predict.
        self._shared_conn: sqlite3.Connection | None = self._make_conn()
        self._migrate()

    def _make_conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self._db_path, check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        return conn

    def _connect(self) -> sqlite3.Connection:
        return self._shared_conn if self._shared_conn is not None else self._make_conn()

    def _migrate(self) -> None:
        conn = self._connect()
        conn.executescript(_DDL)
        row = conn.execute("SELECT version FROM schema_version").fetchone()
        stored = row["version"] if row else 0
        if stored < _CURRENT_SCHEMA_VERSION:
            # Additive only: existing job history is kept across upgrades.
            columns = {r["name"] for r in conn.execute("PRAGMA table_info(jobs)")}
            if "tenant_id" not in columns:
                conn.execute("ALTER TABLE jobs ADD COLUMN tenant_id TEXT")
            conn.execute("DELETE FROM schema_version")
            conn.execute(
                "INSERT INTO schema_version (version) VALUES (?)",
                (_CURRENT_SCHEMA_VERSION,),
            )
            conn.commit()

    # ------------------------------------------------------------------
    # Sync helpers (called from thread pool)
    # ------------------------------------------------------------------

    def _sync_create(self, job: Job) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO jobs (id, model_name, model_version, payload, status, device, "
                "created_at, started_at, finished_at, result, error_type, error_message, tenant_id) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    str(job.id), job.model_name, job.model_version,
                    json.dumps(job.payload), job.status.value, job.device,
                    job.created_at.isoformat(),
                    job.started_at.isoformat() if job.started_at else None,
                    job.finished_at.isoformat() if job.finished_at else None,
                    json.dumps(job.result) if job.result is not None else None,
                    job.error_types if job.error_types is not None else None,
                    job.error_message if job.error_message is not None else None,
                    job.tenant_id,
                ),
            )
            conn.commit()

    def _sync_get(self, job_id: UUID) -> Job:
        with self._lock:
            conn = self._connect()
            row = conn.execute(
                "SELECT * FROM jobs WHERE id = ?", (str(job_id),)
            ).fetchone()

        if not row:
            raise KeyError(f"Job {job_id} not found")

        return Job(
            id=UUID(row["id"]),
            model_name=row["model_name"],
            model_version=row["model_version"],
            payload=json.loads(row["payload"]),
            status=JobStatus(row["status"]),
            device=row["device"],
            created_at=datetime.fromisoformat(row["created_at"]),
            started_at=datetime.fromisoformat(row["started_at"]) if row["started_at"] else None,
            finished_at=datetime.fromisoformat(row["finished_at"]) if row["finished_at"] else None,
            result=json.loads(row["result"]) if row["result"] else None,
            error_types=row["error_type"],
            error_message=row["error_message"],
            tenant_id=row["tenant_id"],
        )

    def _sync_update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        started_at: Optional[datetime] = None,
        finished_at: Optional[datetime] = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET status = ?, started_at = COALESCE(?, started_at), finished_at = COALESCE(?, finished_at) WHERE id = ?",
                (
                    status.value,
                    started_at.isoformat() if started_at else None,
                    finished_at.isoformat() if finished_at else None,
                    str(job_id),
                ),
            )
            conn.commit()

    def _sync_update_result(self, job_id: UUID, result: Any, finished_at: datetime) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET result = ?, finished_at = ?, status = ? WHERE id = ?",
                (json.dumps(result), finished_at.isoformat(), JobStatus.SUCCEEDED.value, str(job_id)),
            )
            conn.commit()

    def _sync_update_error(
        self, job_id: UUID, error_types: str, error_message: str, finished_at: datetime
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE jobs SET error_type = ?, error_message = ?, finished_at = ?, status = ? WHERE id = ?",
                (error_types, error_message, finished_at.isoformat(), JobStatus.FAILED.value, str(job_id)),
            )
            conn.commit()

    def _sync_reap_stuck(self, before: datetime) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                """
                UPDATE jobs
                SET status = ?, error_message = 'reaped: worker did not complete in time',
                    finished_at = ?
                WHERE status = ? AND started_at < ?
                """,
                (
                    JobStatus.FAILED.value,
                    datetime.now(timezone.utc).isoformat(),
                    JobStatus.RUNNING.value,
                    before.isoformat(),
                ),
            )
            conn.commit()
            return cur.rowcount

    def _sync_count_by_status(self) -> dict:
        with self._lock:
            conn = self._connect()
            rows = conn.execute(
                "SELECT model_name, model_version, status, COUNT(*) AS n FROM jobs "
                "GROUP BY model_name, model_version, status"
            ).fetchall()
        return {(r["model_name"], r["model_version"], r["status"]): r["n"] for r in rows}

    # ------------------------------------------------------------------
    # Async interface
    # ------------------------------------------------------------------

    async def _run(self, fn, *args):
        loop = asyncio.get_event_loop()
        return await loop.run_in_executor(None, fn, *args)

    async def create(self, job: Job) -> None:
        await self._run(self._sync_create, job)

    async def get(self, job_id: UUID) -> Job:
        return await self._run(self._sync_get, job_id)

    async def update_status(
        self,
        job_id: UUID,
        status: JobStatus,
        started_at: Optional[datetime] = None,
        finished_at: Optional[datetime] = None,
    ) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, self._sync_update_status, job_id, status, started_at, finished_at
        )

    async def update_result(self, job_id: UUID, result: Any, finished_at: datetime) -> None:
        await self._run(self._sync_update_result, job_id, result, finished_at)

    async def update_error(
        self, job_id: UUID, error_types: str, error_message: str, finished_at: datetime
    ) -> None:
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None, self._sync_update_error, job_id, error_types, error_message, finished_at
        )

    async def reap_stuck(self, before: datetime) -> int:
        return await self._run(self._sync_reap_stuck, before)

    async def count_by_status(self) -> dict:
        return await self._run(self._sync_count_by_status)
