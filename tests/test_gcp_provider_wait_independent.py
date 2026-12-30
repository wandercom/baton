"""Offline checks for completion of the worker's neighbor update."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest

from baton.providers.gcp import GCPProvider
from baton.schemas import CircuitSpec, EdgeSpec, NodeSpec, NodeStatus
from tests.test_gcp import _make_target, _mock_gcp_modules


class _NeighborUpdate:
    def __init__(self):
        self.started = asyncio.Event()
        self.release = asyncio.Event()
        self.finished = asyncio.Event()
        self.cancelled = asyncio.Event()
        self.error = None

    async def result(self):
        self.started.set()
        try:
            await self.release.wait()
            if self.error:
                raise self.error
            return SimpleNamespace(uri="https://worker.invalid")
        except asyncio.CancelledError:
            self.cancelled.set()
            raise
        finally:
            self.finished.set()


@asynccontextmanager
async def _deploy_worker(*, existing=False, build=False):
    circuit = CircuitSpec(
        name="demo",
        nodes=[
            NodeSpec(name="worker", port=9080, metadata={"service_dir": "worker"}),
            NodeSpec(name="queue", port=9081),
        ],
        edges=[EdgeSpec(source="worker", target="queue")],
    )
    config = {"project": "demo-project"}
    if build:
        config["build"] = "true"
    target = _make_target(config=config, namespace="lab", region="")
    modules, client = _mock_gcp_modules()
    modules["google.cloud.run_v2"].EnvVar = SimpleNamespace
    modules["google.cloud.run_v2"].Service = SimpleNamespace
    neighbor = _NeighborUpdate()
    worker = AsyncMock()
    worker.result.return_value = SimpleNamespace(uri="https://worker.invalid")
    queue = AsyncMock()
    queue.result.return_value = SimpleNamespace(uri="https://queue.invalid")
    client.create_service.side_effect = [
        RuntimeError("already exists") if existing else worker,
        queue,
    ]
    client.update_service.side_effect = [worker, neighbor] if existing else [neighbor]

    # Elapse any fixed delay immediately. Only release can complete the update.
    with (
        patch.dict(sys.modules, modules),
        patch("baton.image.ImageBuilder", autospec=True) as builder,
        patch("asyncio.sleep", new_callable=AsyncMock),
    ):
        deployment = asyncio.create_task(GCPProvider().deploy(circuit, target))
        started = asyncio.create_task(neighbor.started.wait())
        try:
            # A missing result() call must fail instead of hanging the test.
            await asyncio.wait({deployment, started}, return_when=asyncio.FIRST_COMPLETED)
            assert neighbor.started.is_set()
            assert not deployment.done()
            assert not neighbor.finished.is_set()

            parent = "projects/demo-project/locations/us-central1"
            first = client.create_service.await_args_list[0].kwargs
            assert first["parent"] == parent
            assert first["service_id"] == "lab-demo-worker"
            assert first["service"].template.containers[0].ports[0].container_port == 8080
            assert client.update_service.await_count == (2 if existing else 1)
            service = client.update_service.await_args.kwargs["service"]
            assert service.name == f"{parent}/services/lab-demo-worker"
            container = service.template.containers[0]
            assert {item.name: item.value for item in container.env} == {
                "BATON_NODE_NAME": "worker",
                "BATON_QUEUE_URL": "https://queue.invalid",
            }
            if build:
                tag = "gcr.io/demo-project/demo-worker:latest"
                builder.return_value.build.assert_awaited_once_with("worker", "worker", tag=tag)
                builder.return_value.push.assert_awaited_once_with(tag)
            else:
                builder.assert_not_called()
            yield deployment, neighbor
        finally:
            neighbor.release.set()
            started.cancel()
            deployment.cancel()
            await asyncio.gather(started, deployment, return_exceptions=True)


@pytest.mark.parametrize("existing", [False, True], ids=["new", "existing"])
@pytest.mark.parametrize("build", [False, True], ids=["prebuilt", "build"])
def test_deploy_waits_for_neighbor_update(existing, build):
    async def check():
        async with _deploy_worker(existing=existing, build=build) as (deployment, update):
            update.release.set()
            state = await deployment
            assert update.finished.is_set()
            assert not update.cancelled.is_set()
            assert state.adapters["worker"].status == NodeStatus.ACTIVE
            assert "worker" in state.live_nodes

    asyncio.run(check())


def test_deploy_reports_neighbor_update_failure(caplog):
    async def check():
        async with _deploy_worker() as (deployment, update):
            update.error = RuntimeError("revision rejected")
            update.release.set()
            await deployment
            assert update.finished.is_set()
            assert "Could not update [worker] with neighbor URLs: revision rejected" in caplog.text

    asyncio.run(check())


def test_cancel_deploy_stops_neighbor_update():
    async def check():
        async with _deploy_worker() as (deployment, update):
            deployment.cancel()
            with pytest.raises(asyncio.CancelledError):
                await deployment
            assert update.cancelled.is_set()
            assert update.finished.is_set()

    asyncio.run(check())
