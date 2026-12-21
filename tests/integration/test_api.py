import asyncio
import time
from collections.abc import Callable
from pathlib import Path

import httpx
import pytest
from tests.conftest import SlowMLModel

from ml_batch_service.api.main import create_app
from ml_batch_service.config import Settings


async def test_full_http_lifecycle_and_error_codes(
    tmp_path: Path,
    iris_payload_factory: Callable[[int], dict[str, list[dict[str, float]]]],
) -> None:
    settings = Settings(db_path=tmp_path / "api.db", worker_count=2)
    app = create_app(settings=settings)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        health = await client.get("/health")
        assert health.status_code == 200
        assert health.json() == {"status": "ok"}

        batch_payload = {
            "items": [
                {
                    "sepal_length": 5.1,
                    "sepal_width": 3.5,
                    "petal_length": 1.4,
                    "petal_width": 0.2,
                },
                {
                    "sepal_length": 6.9,
                    "sepal_width": 3.1,
                    "petal_length": 5.4,
                    "petal_width": 2.1,
                },
            ]
        }
        create_resp = await client.post("/api/v1/jobs", json=batch_payload)
        assert create_resp.status_code == 202
        body = create_resp.json()
        job_id = body["job_id"]
        assert body["status"] == "pending"

        status_data: dict[str, object] = {}
        for _ in range(100):
            status_resp = await client.get(f"/api/v1/jobs/{job_id}")
            assert status_resp.status_code == 200
            status_data = status_resp.json()
            if status_data["status"] == "completed":
                break
            await asyncio.sleep(0.01)
        assert status_data["status"] == "completed"
        assert status_data["error"] is None

        result_resp = await client.get(f"/api/v1/jobs/{job_id}/result")
        assert result_resp.status_code == 200
        assert result_resp.json() == {
            "job_id": job_id,
            "predictions": ["setosa", "virginica"],
        }

        list_resp = await client.get("/api/v1/jobs")
        assert list_resp.status_code == 200
        jobs_list = list_resp.json()
        assert len(jobs_list) == 1
        assert jobs_list[0]["job_id"] == job_id
        assert "input_json" not in jobs_list[0]
        assert "result_json" not in jobs_list[0]

        missing_status = await client.get("/api/v1/jobs/does-not-exist")
        assert missing_status.status_code == 404

        missing_result = await client.get("/api/v1/jobs/does-not-exist/result")
        assert missing_result.status_code == 404

        empty_batch = await client.post(
            "/api/v1/jobs",
            json=iris_payload_factory(0),
        )
        assert empty_batch.status_code == 422

        oversized_batch = await client.post(
            "/api/v1/jobs",
            json=iris_payload_factory(1001),
        )
        assert oversized_batch.status_code == 422


@pytest.mark.asyncio
async def test_health_not_blocked_and_unfinished_result_returns_409(
    tmp_path: Path,
    iris_payload_factory: Callable[[int], dict[str, list[dict[str, float]]]],
) -> None:
    settings = Settings(db_path=tmp_path / "slow.db", worker_count=1)
    slow_model = SlowMLModel(delay_seconds=0.35)
    app = create_app(settings=settings, model=slow_model)

    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app),
            base_url="http://test",
        ) as client,
    ):
        create_resp = await client.post("/api/v1/jobs", json=iris_payload_factory(3))
        assert create_resp.status_code == 202
        job_id = create_resp.json()["job_id"]

        await asyncio.sleep(0.03)

        t0 = time.perf_counter()
        health_resp = await client.get("/health")
        health_elapsed = time.perf_counter() - t0

        assert health_resp.status_code == 200
        assert health_elapsed < 0.2

        conflict_resp = await client.get(f"/api/v1/jobs/{job_id}/result")
        assert conflict_resp.status_code == 409

        for _ in range(100):
            done_resp = await client.get(f"/api/v1/jobs/{job_id}/result")
            if done_resp.status_code == 200:
                assert done_resp.json()["predictions"] == ["setosa", "setosa", "setosa"]
                break
            await asyncio.sleep(0.02)
        else:
            raise AssertionError("Slow job did not finish in time")
