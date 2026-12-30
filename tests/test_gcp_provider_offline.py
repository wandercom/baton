"""Exercise Cloud Run requests and responses without cloud or asyncio plugins."""

import asyncio
import sys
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

PARENT = "projects/demo-project/locations/us-central1"
API = f"{PARENT}/services/test-ns-demo-app-api"
WORKER = f"{PARENT}/services/test-ns-demo-app-job-worker"
API_URL = "https://api.example.invalid"
WORKER_URL = "https://worker.example.invalid"


@pytest.fixture
def circuit():
    return CircuitSpec(
        name="demo-app",
        nodes=[
            NodeSpec(name="api", port=9080, metadata={"service_dir": "api"}),
            NodeSpec(name="job-worker", port=9081, metadata={"service_dir": "jobs"}),
        ],
        edges=[EdgeSpec(source="api", target="job-worker")],
    )


@pytest.fixture
def target():
    return DeploymentTarget(
        provider="gcp", namespace="Test_NS", config={"project": "demo-project"}
    )


def operation(uri=""):
    return SimpleNamespace(result=AsyncMock(return_value=SimpleNamespace(uri=uri)))


@pytest.fixture
def client(monkeypatch):
    client = AsyncMock()
    client.create_service.side_effect = [operation(API_URL), operation(WORKER_URL)]
    client.update_service.return_value = operation()
    run_v2 = SimpleNamespace(
        ServicesAsyncClient=lambda: client,
        Service=SimpleNamespace,
        RevisionTemplate=SimpleNamespace,
        Container=SimpleNamespace,
        ContainerPort=SimpleNamespace,
        EnvVar=SimpleNamespace,
    )
    policy = SimpleNamespace(Policy=SimpleNamespace, Binding=SimpleNamespace)
    cloud = SimpleNamespace(run_v2=run_v2)
    iam = SimpleNamespace(v1=SimpleNamespace(policy_pb2=policy))
    monkeypatch.setitem(sys.modules, "google", SimpleNamespace(cloud=cloud, iam=iam))
    monkeypatch.setitem(sys.modules, "google.cloud", cloud)
    monkeypatch.setitem(sys.modules, "google.cloud.run_v2", run_v2)
    monkeypatch.setitem(sys.modules, "google.iam", iam)
    monkeypatch.setitem(sys.modules, "google.iam.v1", iam.v1)
    monkeypatch.setitem(sys.modules, "google.iam.v1.policy_pb2", policy)
    return client


def test_service_id_normalizes_each_part():
    assert _service_id("Demo_App", "Job_Worker", "Test_NS") == "test-ns-demo-app-job-worker"
    assert _service_id("Demo_App", "Job_Worker", "") == "demo-app-job-worker"


@pytest.mark.parametrize("method", ["deploy", "teardown", "status"])
def test_project_required(client, circuit, method):
    with pytest.raises(ValueError, match="project"):
        asyncio.run(getattr(GCPProvider(), method)(circuit, DeploymentTarget(provider="gcp")))


def test_dotted_sdk_imports_use_fakes(client):
    import google.cloud.run_v2 as run_v2
    import google.iam.v1.policy_pb2 as policy

    assert run_v2.ServicesAsyncClient() is client
    assert policy.Policy is SimpleNamespace


@pytest.fixture
def builder(monkeypatch):
    built = set()

    async def build(node, service_dir, *, tag):
        built.add(tag)

    async def push(tag):
        assert tag in built, f"push before build: {tag}"

    builder = AsyncMock()
    builder.build.side_effect = build
    builder.push.side_effect = push
    monkeypatch.setattr("baton.image.ImageBuilder", lambda *args, **kwargs: builder)
    return builder


def test_push_requires_completed_build(builder):
    tag = "gcr.io/demo-project/demo-app-api:latest"
    other = "gcr.io/demo-project/demo-app-job-worker:latest"
    asyncio.run(builder.build("job-worker", "jobs", tag=other))
    with pytest.raises(AssertionError, match="before build"):
        asyncio.run(builder.push(tag))
    asyncio.run(builder.build("api", "api", tag=tag))
    asyncio.run(builder.push(tag))


def test_build_create_and_wire_services(client, circuit, target, builder):
    target = target.model_copy(update={"config": {**target.config, "build": "true"}})
    state = asyncio.run(GCPProvider().deploy(circuit, target))

    api_tag = "gcr.io/demo-project/demo-app-api:latest"
    worker_tag = "gcr.io/demo-project/demo-app-job-worker:latest"
    for push in builder.push.await_args_list:
        assert push.args[0] == push.args[0].lower()
    assert builder.build.await_args_list == [
        call("api", "api", tag=api_tag),
        call("job-worker", "jobs", tag=worker_tag),
    ]
    assert builder.push.await_args_list == [call(api_tag), call(worker_tag)]
    assert state.live_nodes == ["api", "job-worker"]
    assert all(state.adapters[n].status == NodeStatus.ACTIVE for n in state.live_nodes)
    policies = client.set_iam_policy.await_args_list
    assert [req.kwargs["request"]["resource"] for req in policies] == [API, WORKER]

    api, worker = client.create_service.await_args_list
    for request, name, tag, node in [
        (api, API, api_tag, "api"),
        (worker, WORKER, worker_tag, "job-worker"),
    ]:
        assert request.kwargs["parent"] == PARENT
        assert request.kwargs["service_id"] == name.rsplit("/", 1)[1]
        container, = request.kwargs["service"].template.containers
        assert container.image == tag
        assert [(var.name, var.value) for var in container.env] == [("BATON_NODE_NAME", node)]
        assert [port.container_port for port in container.ports] == [8080]

    update, = client.update_service.await_args_list
    client.update_service.return_value.result.assert_awaited_once_with()
    service = update.kwargs["service"]
    assert service.name == API
    container, = service.template.containers
    assert container.image == api_tag
    assert [port.container_port for port in container.ports] == [8080]
    assert {var.name: var.value for var in container.env} == {
        "BATON_NODE_NAME": "api",
        "BATON_JOB_WORKER_URL": WORKER_URL,
    }


def test_existing_worker_update_supplies_neighbor_url(client, circuit, target):
    client.create_service.side_effect = [operation(API_URL), RuntimeError("Already Exists")]
    worker_update = operation(WORKER_URL)
    neighbor_update = operation()
    client.update_service.side_effect = [worker_update, neighbor_update]
    state = asyncio.run(GCPProvider().deploy(circuit, target))

    worker, api = [req.kwargs["service"] for req in client.update_service.await_args_list]
    worker_update.result.assert_awaited_once_with()
    neighbor_update.result.assert_awaited_once_with()
    assert worker.name == WORKER
    assert [port.container_port for port in worker.template.containers[0].ports] == [8080]
    assert worker.template.containers[0].image == "gcr.io/demo-project/demo-app-job-worker:latest"
    assert api.name == API
    env = {var.name: var.value for var in api.template.containers[0].env}
    assert env["BATON_JOB_WORKER_URL"] == WORKER_URL
    assert state.adapters["job-worker"].status == NodeStatus.ACTIVE
    assert state.live_nodes == ["api", "job-worker"]


@pytest.mark.parametrize("existing_worker", [False, True])
@pytest.mark.parametrize("blocked, turns", [(False, 0), (True, 0), (True, 5)])
def test_deploy_waits_for_neighbor_update(
    client, circuit, target, existing_worker, blocked, turns
):
    neighbor = client.update_service.return_value
    if existing_worker:
        client.create_service.side_effect = [operation(API_URL), RuntimeError("Already Exists")]
        client.update_service.side_effect = [operation(WORKER_URL), neighbor]

    def deploy():
        return GCPProvider().deploy(circuit, target)

    assert_neighbor_completion(deploy, neighbor, blocked, turns)


@pytest.mark.parametrize("detached", [False, True])
def test_neighbor_completion_detects_delayed_return(detached):
    neighbor = operation()

    async def deploy():
        if detached:
            asyncio.create_task(neighbor.result())
        else:
            await neighbor.result()
        await asyncio.sleep(0.2)
        return SimpleNamespace(live_nodes=["api", "job-worker"])

    if detached:
        with pytest.raises(AssertionError, match="deploy returned while"):
            assert_neighbor_completion(deploy, neighbor, True, 0)
    else:
        assert_neighbor_completion(deploy, neighbor, True, 0)


def assert_neighbor_completion(run_deploy, neighbor, blocked, turns):
    async def check_completion():
        started = asyncio.get_running_loop().create_future()
        release = asyncio.Event()
        finished = asyncio.Event()
        if not blocked:
            release.set()

        async def result():
            started.set_result(None)
            await release.wait()
            finished.set()

        async def deploy_and_record_completion():
            state = await run_deploy()
            return state, finished.is_set()

        neighbor.result.side_effect = result
        deploy = asyncio.create_task(deploy_and_record_completion())
        await asyncio.wait({started, deploy}, return_when=asyncio.FIRST_COMPLETED)
        if deploy.done():
            deploy.result()  # Surface provider errors before checking completion order.
        assert started.done(), "deploy returned without starting the neighbor update"
        if blocked:
            message = "deploy returned while the neighbor update was blocked"
            assert not deploy.done(), message
            for _ in range(turns):
                checkpoint = asyncio.Event()
                asyncio.get_running_loop().call_soon(checkpoint.set)
                await checkpoint.wait()
                assert not deploy.done(), message
            await sleep(0)
            done = deploy.done()
            assert not done, message
            release.set()
        state, finished_at_return = await deploy
        assert finished_at_return
        neighbor.result.assert_awaited_once_with()
        assert state.live_nodes == ["api", "job-worker"]

    # Keep the scheduling point but let any delay elapse before releasing the update.
    sleep = asyncio.sleep

    async def yield_once(delay, result=None):
        return await sleep(0, result)

    with patch.object(asyncio, "sleep", yield_once):
        asyncio.run(check_completion())


def test_failed_worker_is_faulted_and_unroutable(client, circuit, target):
    client.create_service.side_effect = [operation(API_URL), RuntimeError("quota exceeded")]
    state = asyncio.run(GCPProvider().deploy(circuit, target))

    assert state.adapters["job-worker"].status == NodeStatus.FAULTED
    assert state.live_nodes == ["api"]
    client.update_service.assert_not_awaited()


@pytest.mark.parametrize("failure", ["request", "result"])
def test_teardown_continues_after_error_and_clears_urls(client, circuit, target, failure):
    provider = GCPProvider()
    asyncio.run(provider.deploy(circuit, target))
    assert provider._service_urls == {"api": API_URL, "job-worker": WORKER_URL}
    deleted = operation()
    error = RuntimeError("delete failed")
    failed = operation()
    failed.result.side_effect = error
    client.delete_service.side_effect = [error if failure == "request" else failed, deleted]

    asyncio.run(provider.teardown(circuit, target))

    assert client.delete_service.await_args_list == [call(name=API), call(name=WORKER)]
    if failure == "result":
        failed.result.assert_awaited_once_with()
    deleted.result.assert_awaited_once_with()
    assert provider._service_urls == {}


@pytest.mark.parametrize("indices", [[], [0], [1], [0, 0], [1, 1]])
def test_missing_readiness_condition(client, circuit, target, indices):
    api = service_status(API_URL, 4, 4)
    api.conditions = [api.conditions[i] for i in indices]
    client.get_service.side_effect = [api, service_status(WORKER_URL, 4, 4)]

    state = asyncio.run(GCPProvider().status(circuit, target))

    assert state.live_nodes == ["job-worker"]
    assert state.adapters["api"].status == NodeStatus.LISTENING
    assert state.collapse_level == CollapseLevel.PARTIAL


def service_status(uri, routes, configurations):
    return SimpleNamespace(
        uri=uri,
        conditions=[
            SimpleNamespace(type_="RoutesReady", state=SimpleNamespace(value=routes)),
            SimpleNamespace(type_="ConfigurationsReady", state=SimpleNamespace(value=configurations)),
        ],
    )


@pytest.mark.parametrize(
    "api, worker, live, level",
    [
        ((4, 4), (4, 4), ["api", "job-worker"], CollapseLevel.FULL_LIVE),
        ((4, 4), (4, 2), ["api"], CollapseLevel.PARTIAL),
        ((2, 4), (4, 4), ["job-worker"], CollapseLevel.PARTIAL),
        ((2, 2), (2, 2), [], CollapseLevel.FULL_MOCK),
    ],
)
def test_readiness_requires_both_conditions(client, circuit, target, api, worker, live, level):
    client.get_service.side_effect = [
        service_status(API_URL, *api),
        service_status(WORKER_URL, *worker),
    ]
    state = asyncio.run(GCPProvider().status(circuit, target))

    assert client.get_service.await_args_list == [call(name=API), call(name=WORKER)]
    assert state.live_nodes == live
    assert state.collapse_level == level
    for node in circuit.nodes:
        expected = NodeStatus.ACTIVE if node.name in live else NodeStatus.LISTENING
        assert state.adapters[node.name].status == expected
