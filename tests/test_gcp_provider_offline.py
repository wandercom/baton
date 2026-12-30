"""Offline deployment, teardown, and readiness checks."""

from __future__ import annotations

import asyncio
import sys
from contextlib import asynccontextmanager
from types import SimpleNamespace
from unittest.mock import AsyncMock, call, patch

import pytest

from baton.providers.gcp import GCPProvider, _service_id
from baton.schemas import (
    CircuitSpec,
    CollapseLevel,
    DeploymentTarget,
    EdgeSpec,
    NodeSpec,
    NodeStatus,
)
from tests.test_gcp import _mock_gcp_modules

PARENT = "projects/paper-lab/locations/us-central1"
IDS = ["blue-box-demo-worker", "blue-box-demo-data-store"]
NAMES = [f"{PARENT}/services/{service_id}" for service_id in IDS]
URLS = ["https://worker.invalid", "https://store.invalid"]


@pytest.fixture
def client():
    modules, client = _mock_gcp_modules()
    run = modules["google.cloud.run_v2"]
    for name in ("Service", "RevisionTemplate", "Container", "ContainerPort", "EnvVar"):
        setattr(run, name, SimpleNamespace)
    with patch.dict(sys.modules, modules):
        yield client


@pytest.fixture
def circuit():
    return CircuitSpec(
        name="demo",
        nodes=[
            NodeSpec(name="worker", port=9080, metadata={"service_dir": "jobs"}),
            NodeSpec(name="data-store", port=9081, metadata={"service_dir": "data"}),
        ],
        edges=[EdgeSpec(source="worker", target="data-store")],
    )


def _target(**config):
    return DeploymentTarget(
        provider="gcp", namespace="Blue_Box", config={"project": "paper-lab", **config}
    )


def _operation(url):
    return SimpleNamespace(result=AsyncMock(return_value=SimpleNamespace(uri=url)))


def test_service_id_without_namespace():
    assert _service_id("Demo_App", "data_store", "") == "demo-app-data-store"


@pytest.mark.parametrize("method", ["deploy", "status", "teardown"])
def test_project_required(client, circuit, method):
    with pytest.raises(ValueError, match="project"):
        operation = getattr(GCPProvider(), method)(circuit, DeploymentTarget(provider="gcp"))
        asyncio.run(asyncio.wait_for(operation, timeout=5))
    assert not client.mock_calls


def _check_container(service, image, expected_env):
    container, = service.template.containers
    assert container.image == image
    assert [port.container_port for port in container.ports] == [8080]
    assert {item.name: item.value for item in container.env} == expected_env


@asynccontextmanager
async def _pending_deployment(coro, started):
    deployment = asyncio.create_task(coro)
    waiting = asyncio.create_task(started.wait())
    loop = asyncio.get_running_loop()
    try:
        # The watchdog only bounds stalls. The operation stays gated by release.
        async with asyncio.timeout(5):
            await asyncio.wait([waiting, deployment], return_when=asyncio.FIRST_COMPLETED)
            assert started.is_set()
            assert not deployment.done()

        # Queue a marker after shorter timers so their waiters resume before we check.
        marker = asyncio.Event()
        clock = loop.time
        loop.call_later(3600, marker.set)
        with patch.object(loop, "time", lambda: clock() + 3600):
            async with asyncio.timeout(5):
                await marker.wait()
                assert not deployment.done()
                yield deployment
    finally:
        waiting.cancel()
        deployment.cancel()
        await asyncio.gather(waiting, deployment, return_exceptions=True)


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("build", [False, True])
@pytest.mark.parametrize("cancel", [False, True])
def test_neighbor_update(client, circuit, existing, build, cancel):
    target = _target(build="true") if build else _target()
    worker, store = map(_operation, URLS)
    started = asyncio.Event()
    release = asyncio.Event()
    outcomes = []

    async def result():
        started.set()
        try:
            await release.wait()
        except asyncio.CancelledError:
            outcomes.append("cancelled")
            raise
        outcomes.append("completed")
        return SimpleNamespace(uri=URLS[0])

    neighbor = SimpleNamespace(result=AsyncMock(side_effect=result))
    if existing:
        client.create_service.side_effect = [RuntimeError("Already exists"), store]
        client.update_service.side_effect = [worker, neighbor]
    else:
        client.create_service.side_effect = [worker, store]
        client.update_service.side_effect = [neighbor]

    async def exercise():
        deploy = GCPProvider().deploy(circuit, target)
        async with _pending_deployment(deploy, started) as deployment:
            assert not deployment.done()
            assert started.is_set()
            assert not outcomes
            if cancel:
                # A detached operation survives cancellation even if deploy delays its return.
                deployment.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await deployment
                assert outcomes == ["cancelled"]
            else:
                release.set()
                state = await deployment
                assert outcomes == ["completed"]
                assert state.live_nodes == ["worker", "data-store"]
                for node, tag in zip(circuit.nodes, tags):
                    adapter = state.adapters[node.name]
                    assert adapter.status == NodeStatus.ACTIVE
                    assert adapter.service.command == tag

    tags = ["gcr.io/paper-lab/demo-worker:latest", "gcr.io/paper-lab/demo-data-store:latest"]
    with patch("baton.image.ImageBuilder", autospec=True) as builder:
        asyncio.run(exercise())
        if build:
            builder.assert_called_once_with(".", circuit_name="demo")
            assert builder.return_value.build.await_args_list == [
                call("worker", "jobs", tag=tags[0]),
                call("data-store", "data", tag=tags[1]),
            ]
            assert builder.return_value.push.await_args_list == [call(tag) for tag in tags]
        else:
            builder.assert_not_called()

    worker.result.assert_awaited_once_with()
    store.result.assert_awaited_once_with()
    neighbor.result.assert_awaited_once_with()
    creates = client.create_service.await_args_list
    assert [c.kwargs["parent"] for c in creates] == [PARENT, PARENT]
    assert [c.kwargs["service_id"] for c in creates] == IDS
    for request, node, tag in zip(creates, circuit.nodes, tags):
        _check_container(request.kwargs["service"], tag, {"BATON_NODE_NAME": node.name})

    updates = [c.kwargs["service"] for c in client.update_service.await_args_list]
    assert [service.name for service in updates] == [NAMES[0]] * (2 if existing else 1)
    if existing:
        _check_container(updates[0], tags[0], {"BATON_NODE_NAME": "worker"})
    _check_container(
        updates[-1], tags[0], {"BATON_NODE_NAME": "worker", "BATON_DATA_STORE_URL": URLS[1]}
    )


def test_failed_neighbor_deployment(client, circuit):
    failed = _operation(URLS[1])
    failed.result.side_effect = RuntimeError("creation failed")
    client.create_service.side_effect = [_operation(URLS[0]), failed]
    state = asyncio.run(asyncio.wait_for(GCPProvider().deploy(circuit, _target()), timeout=5))
    assert state.live_nodes == ["worker"]
    assert state.adapters["data-store"].status == NodeStatus.FAULTED
    client.update_service.assert_not_awaited()


def test_neighbor_update_failure_is_reported(client, circuit, caplog):
    client.create_service.side_effect = list(map(_operation, URLS))
    update = _operation(URLS[0])
    update.result.side_effect = RuntimeError("revision rejected")
    client.update_service.return_value = update
    state = asyncio.run(asyncio.wait_for(GCPProvider().deploy(circuit, _target()), timeout=5))
    assert "Could not update [worker] with neighbor URLs: revision rejected" in caplog.text
    assert state.live_nodes == ["worker", "data-store"]


def test_teardown_continues_after_failure(client, circuit):
    provider = GCPProvider()
    provider._service_urls.update({"worker": URLS[0], "data-store": URLS[1]})
    first, second = map(_operation, URLS)
    first.result.side_effect = RuntimeError("already gone")
    client.delete_service.side_effect = [first, second]
    asyncio.run(provider.teardown(circuit, _target()))
    assert client.delete_service.await_args_list == [call(name=name) for name in NAMES]
    first.result.assert_awaited_once_with()
    second.result.assert_awaited_once_with()
    assert provider._service_urls == {}


def _service(url, states):
    types = ["RoutesReady", "ConfigurationsReady"]
    return SimpleNamespace(
        uri=url,
        conditions=[
            SimpleNamespace(type_=name, state=SimpleNamespace(value=value))
            for name, value in zip(types, states)
        ],
    )


@pytest.mark.parametrize("states", [[], [4], [4, 3], [3, 4], [4, 4]])
def test_readiness(client, circuit, states):
    client.get_service.side_effect = [_service(URLS[0], states), _service(URLS[1], [4, 4])]
    state = asyncio.run(GCPProvider().status(circuit, _target()))
    assert client.get_service.await_args_list == [call(name=name) for name in NAMES]
    assert state.adapters["worker"].service.command == URLS[0]
    assert state.adapters["data-store"].status == NodeStatus.ACTIVE
    if states == [4, 4]:
        assert state.adapters["worker"].status == NodeStatus.ACTIVE
        assert state.live_nodes == ["worker", "data-store"]
        assert state.collapse_level == CollapseLevel.FULL_LIVE
    else:
        assert state.adapters["worker"].status == NodeStatus.LISTENING
        assert state.live_nodes == ["data-store"]
        assert state.collapse_level == CollapseLevel.PARTIAL


def test_missing_services(client, circuit):
    client.get_service.side_effect = RuntimeError("not found")
    state = asyncio.run(GCPProvider().status(circuit, _target()))
    assert state.live_nodes == []
    assert state.collapse_level == CollapseLevel.FULL_MOCK
    for node in circuit.nodes:
        assert state.adapters[node.name].status == NodeStatus.IDLE
