import json
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path
from typing import override

import aiosqlite

from ml_batch_service.domain.models import IrisFeatures, Job, JobStatus, JobSummary
from ml_batch_service.domain.protocols import JobRepository


class SqliteJobRepository(JobRepository):
    """Sqlite for store prediction results."""

    def __init__(self, db_path: Path) -> None:
        """Ininialize path and connection."""
        self._db_path = db_path
        self._conn: aiosqlite.Connection | None = None

    def _require_conn(self) -> aiosqlite.Connection:
        """Return active connection or raise not connected."""
        if self._conn is None:
            raise RuntimeError("Repository is no connected. Call connect() first.")
        return self._conn

    async def connect(self) -> None:
        """Open sql connection and create schemas."""
        self._conn = await aiosqlite.connect(self._db_path)
        self._conn.row_factory = aiosqlite.Row
        await self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS jobs (
                id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                input_json TEXT NOT NULL,
                result_json TEXT NULL,
                error TEXT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        await self._conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_jobs_created_at ON jobs (created_at DESC)
            """
        )
        await self._conn.commit()

    async def close(self) -> None:
        """Close connection if open."""
        if self._conn is not None:
            await self._conn.close()
            self._conn = None

    @override
    async def create(self, job: Job) -> None:
        conn = self._require_conn()
        await conn.execute(
            """
            INSERT INTO jobs (
                id, status, input_json, result_json, error, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                job.id,
                job.status.value,
                json.dumps([asdict(item) for item in job.items]),
                json.dumps(job.result) if job.result is not None else None,
                job.error,
                job.created_at.isoformat(),
                job.updated_at.isoformat(),
            ),
        )
        await conn.commit()

    @override
    async def get(self, job_id: str) -> Job | None:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT id, status, input_json, result_json, error, created_at, updated_at
            FROM jobs
            WHERE id = ?
            """,
            (job_id,),
        ) as cur:
            row = await cur.fetchone()
        if row is None:
            return None
        get_result = Job(
            id=row["id"],
            status=JobStatus(row["status"]),
            items=[IrisFeatures(**raw) for raw in json.loads(row["input_json"])],
            result=[str(x) for x in json.loads(row["result_json"])]
            if row["result_json"] is not None
            else None,
            created_at=datetime.fromisoformat(row["created_at"]),
            updated_at=datetime.fromisoformat(row["updated_at"]),
            error=row["error"],
        )
        return get_result

    @override
    async def list_all(self) -> list[JobSummary]:
        conn = self._require_conn()
        async with conn.execute(
            """
            SELECT id, status, created_at, updated_at, error
            FROM jobs
            ORDER BY created_at DESC
            """
        ) as cur:
            rows = await cur.fetchall()
        result = [
            JobSummary(
                id=row["id"],
                status=JobStatus(row["status"]),
                created_at=datetime.fromisoformat(row["created_at"]),
                updated_at=datetime.fromisoformat(row["updated_at"]),
                error=row["error"],
            )
            for row in rows
        ]
        return result

    @override
    async def update_status(
        self,
        job_id: str,
        status: JobStatus,
        result: list[str] | None = None,
        error: str | None = None,
    ) -> None:
        conn = self._require_conn()
        await conn.execute(
            """
            UPDATE jobs
            SET status = ?, result_json = ?, error = ?, updated_at = ?
            WHERE id = ?
            """,
            (
                status.value,
                json.dumps(result) if result is not None else None,
                error,
                datetime.now(UTC).isoformat(),
                job_id,
            ),
        )
        await conn.commit()

    @override
    async def fail_interrupted(self, reason: str) -> int:
        conn = self._require_conn()
        cursor = await conn.execute(
            """
            UPDATE jobs
            SET status = ?, error = ?, updated_at = ?
            WHERE status IN (?, ?)
            """,
            (
                JobStatus.FAILED.value,
                reason,
                datetime.now(UTC).isoformat(),
                JobStatus.PENDING.value,
                JobStatus.RUNNING.value,
            ),
        )
        await conn.commit()
        return cursor.rowcount
