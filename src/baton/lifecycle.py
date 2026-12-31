"""Circuit lifecycle orchestration.

Manages the circuit through: init -> up -> [slot/swap] -> down
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from uuid import uuid4
from weakref import WeakValueDictionary

from baton.adapter import Adapter, BackendTarget
from baton.adapter_control import AdapterControlServer, control_post
from baton.config import load_circuit_config
from baton.dora import EventType, record_event
from baton.process import ProcessManager
from baton.schemas import (
    AdapterState,
    CircuitConfig,
    CircuitSpec,
    CircuitState,
    CollapseLevel,
    EdgePolicy,
    NodeRole,
    NodeSpec,
    NodeStatus,
    RoutingConfig,
    ServiceSlot,
    service_port_for,
)
from baton.state import load_state, save_state, staged_circuit_spec, state_lock
from baton.tracing import SpanExporter, create_span_exporter

logger = logging.getLogger(__name__)


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _resolve_node_policy(circuit: CircuitSpec, node_name: str) -> EdgePolicy | None:
    """Collect edge policies targeting a node and merge with most-restrictive logic."""
    policies = [e.policy for e in circuit.edges if e.target == node_name and e.policy is not None]
    if not policies:
        return None
    if len(policies) == 1:
        return policies[0]
    # Merge: min timeout, max retries, min backoff, min nonzero threshold
    timeout = min(p.timeout_ms for p in policies)
    retries = max(p.retries for p in policies)
    backoff = min(p.retry_backoff_ms for p in policies)
    thresholds = [p.circuit_breaker_threshold for p in policies if p.circuit_breaker_threshold > 0]
    threshold = min(thresholds) if thresholds else 0
    return EdgePolicy(
        timeout_ms=timeout, retries=retries,
        retry_backoff_ms=backoff, circuit_breaker_threshold=threshold,
    )


def _build_ssl_context(tls_config) -> "ssl.SSLContext | None":
    """Create an SSL context from TLS config if cert/key exist."""
    import ssl
    from pathlib import Path as _Path
    if tls_config.mode == "off":
        return None
    cert_path = _Path(tls_config.cert) if tls_config.cert else None
    key_path = _Path(tls_config.key) if tls_config.key else None
    if cert_path and key_path and cert_path.exists() and key_path.exists():
        ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
        ctx.load_cert_chain(str(cert_path), str(key_path))
        return ctx
    return None


_owners: WeakValueDictionary[tuple[int, int], LifecycleManager] = WeakValueDictionary()


def _security_digest(config: CircuitConfig) -> str:
    # Compare settings across processes without sending key paths or token values.
    return hashlib.sha256(config.security.model_dump_json().encode()).hexdigest()


def _project_key(project_dir: str | Path) -> tuple[int, int]:
    # Let the filesystem walk every component (including symlinks and "..").
    info = Path(project_dir).stat()
    return info.st_dev, info.st_ino


def local_owner(project_dir: str | Path) -> LifecycleManager | None:
    owner = _owners.get(_project_key(project_dir))
    if owner and owner.state and owner.state.owner_pid == os.getpid():
        return owner
    return None


def other_owner_alive(state: CircuitState) -> bool:
    pid = getattr(state, "owner_pid", 0) or 0
    if pid <= 0 or pid == os.getpid():
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


async def request_routing(
    project_dir: str | Path, state: CircuitState, action: str, *,
    node: str | None = None, route: RoutingConfig | None = None,
    config: CircuitConfig | None = None, external: bool = False,
) -> None:
    """Submit one command to the recorded generation of the running circuit."""
    if action == "apply" and config is not None:
        node = next(iter(state.adapters), None)
    if not node or node not in state.adapters or node not in state.controls:
        raise ValueError(f"Node '{node}' not found in running circuit")
    payload: dict = {
        "node": node, "owner_id": state.owner_id, "action": action,
        "project": list(_project_key(project_dir)),
    }
    if route is not None:
        payload["route"] = route.model_dump()
    if config is not None:
        payload["circuit"] = config.to_circuit_spec().model_dump()
        payload["security_digest"] = _security_digest(config)
        payload["routing"] = {name: rc.model_dump() for name, rc in config.routing.items()}

    owner = None if external else local_owner(project_dir)
    if owner is not None:
        if node not in owner._controls:
            raise ValueError(f"No running control for '{node}'")
        status, body = owner._controls[node].local_commit(payload)
    else:
        endpoint = state.controls[node]
        status, body = await control_post(
            endpoint.client_host, endpoint.port, "/routing/commit", payload, endpoint=endpoint,
        )
    if status != 200:
        raise RuntimeError(f"Routing request rejected ({status}): {body}")
    if json.loads(body) != {"ok": True, "node": node, "owner_id": state.owner_id}:
        raise ValueError("Invalid routing acknowledgement")


class LifecycleManager:
    """Orchestrates the circuit lifecycle."""

    def __init__(self, project_dir: str | Path):
        self.project_dir = Path(project_dir)
        self._adapters: dict[str, Adapter] = {}
        self._mock_config: CircuitConfig | None = None
        self._mock_backends: dict[str, BackendTarget] = {}
        self._controls: dict[str, AdapterControlServer] = {}
        self._routing_lock = RLock()
        self._process_mgr = ProcessManager()
        self._circuit: CircuitSpec | None = None
        self._state: CircuitState | None = None
        self._span_exporter: SpanExporter | None = None
        self._cert_manager = None  # CertificateManager
        self._federation_server = None  # FederationServer
        self._federation_manager = None  # FederationManager
        self._federation_task: asyncio.Task | None = None
        self._taint_registry = None   # TaintRegistry
        self._taint_scanner = None    # TaintScanner
        self._log_collector = None    # ServiceLogCollector
        self._arbiter_client = None       # ArbiterClient
        self._audit_sidecar = None        # AuditSidecar
        self._arbiter_forwarder = None    # ArbiterSpanForwarder
        self._arbiter_forwarder_task: asyncio.Task | None = None

    @property
    def adapters(self) -> dict[str, Adapter]:
        return dict(self._adapters)

    @property
    def state(self) -> CircuitState | None:
        return self._state

    def prepare_mocks(self, config: CircuitConfig, live_nodes: set[str]) -> None:
        """Use the mock server's configuration snapshot throughout startup."""
        from baton.collapse import compute_mock_backends

        self._mock_config = config
        self._mock_backends = compute_mock_backends(config.to_circuit_spec(), live_nodes=live_nodes)

    async def up(self, mock: bool = True, adapter_host: str = "127.0.0.1") -> CircuitState:
        """Boot the circuit: start all adapters.

        Args:
            mock: Start in mock mode. Without prepared mocks, adapters return 503.
            adapter_host: Host address for adapter servers to bind on.
        """
        config = self._mock_config or load_circuit_config(self.project_dir)
        return await self._boot(config, adapter_host, mock=mock)

    async def _start_node(
        self, node: NodeSpec, spec: CircuitSpec, config: CircuitConfig, adapter_host: str, ssl_ctx,
    ) -> None:
        tls_hostname = node.host
        if adapter_host != "127.0.0.1":
            node = node.model_copy(update={"host": adapter_host})
        adapter = Adapter(node, ssl_context=ssl_ctx)
        self._adapters[node.name] = adapter
        if node.name in self._mock_backends:
            adapter.set_backend(self._mock_backends[node.name])
        await adapter.start()
        adapter.set_policy(_resolve_node_policy(spec, node.name))
        if self._span_exporter:
            adapter.set_span_exporter(self._span_exporter)
        node_tel = config.node_telemetry.get(node.name)
        if node_tel:
            adapter.set_telemetry_rules(node_tel.classes)

        control = AdapterControlServer(adapter, security=config.security, tls_hostname=tls_hostname)
        self._controls[node.name] = control
        control.routing_lock = self._routing_lock
        await control.start()

    async def _boot(
        self, config: CircuitConfig, adapter_host: str, *, mock: bool = True, apply: bool = False,
    ) -> CircuitState:
        from baton.service_log import ServiceLogCollector

        spec = config.to_circuit_spec()
        _validate_routes(spec, config.routing)
        with state_lock(self.project_dir, startup=True):
            key = _project_key(self.project_dir)
            previous = load_state(self.project_dir)
            if local_owner(self.project_dir) or (
                previous and (previous.adapters or previous.owner_id) and other_owner_alive(previous)
            ):
                raise RuntimeError("Circuit already has a running owner")
            self._circuit = spec
            self._log_collector = ServiceLogCollector(self.project_dir)
            self._state = CircuitState(
                circuit_name=spec.name,
                collapse_level=CollapseLevel.FULL_MOCK if mock else CollapseLevel.FULL_LIVE,
                owner_pid=os.getpid(), owner_id=uuid4().hex,
                security_digest=_security_digest(config),
                started_at=_now_iso(), updated_at=_now_iso(),
            )
            try:
                ssl_ctx = _build_ssl_context(config.security.tls)
                if apply:
                    self._span_exporter = create_span_exporter(
                        config.observability.sink, config.observability, self.project_dir,
                    )
                for node in spec.nodes:
                    await self._start_node(node, spec, config, adapter_host, ssl_ctx)
                    self._state.adapters[node.name] = AdapterState(
                        node_name=node.name,
                        status=NodeStatus.ACTIVE if node.name in self._mock_backends else NodeStatus.LISTENING,
                    )
                    self._state.controls[node.name] = self._controls[node.name].endpoint

                if mock and self._mock_config is not None:
                    self._state.live_nodes = [n.name for n in spec.nodes if n.name not in self._mock_backends]
                    self._state.collapse_level = self._compute_collapse_level(self._state)
                if apply:
                    await self._start_services(config, ssl_ctx)
                with self._routing_lock, state_lock(self.project_dir):
                    self._check_nodes(spec, self._state)
                    state = self._state.model_copy(deep=True)
                    changes = _routing_changes(config.routing, state, self._adapters) if apply else {}
                    self._save_routes(state, changes, spec=spec)
                    for control in self._controls.values():
                        control.commit_routing = self._owner_command
                    _owners[key] = self
            except BaseException:
                # Never overwrite a previous snapshot with a half-started circuit.
                self._state = None
                await self.down()
                raise

        if not spec.ingress_nodes:
            logger.warning("No ingress nodes defined. Consider adding --role ingress to entry-point nodes.")
        logger.info(f"Circuit '{spec.name}' is up with {len(self._adapters)} nodes")
        return self._state

    async def down(self) -> None:
        """Tear down the circuit: stop all adapters and processes."""
        for control in self._controls.values():
            control.commit_routing = None
        # Stop audit sidecar
        if self._audit_sidecar:
            await self._audit_sidecar.stop()
            self._audit_sidecar = None

        # Stop Arbiter span forwarder
        if self._arbiter_forwarder:
            self._arbiter_forwarder.stop()
        if self._arbiter_forwarder_task and not self._arbiter_forwarder_task.done():
            self._arbiter_forwarder_task.cancel()
            try:
                await self._arbiter_forwarder_task
            except asyncio.CancelledError:
                pass
            self._arbiter_forwarder_task = None
        self._arbiter_forwarder = None
        self._arbiter_client = None

        # Stop federation
        if self._federation_manager:
            self._federation_manager.stop()
        if self._federation_task and not self._federation_task.done():
            self._federation_task.cancel()
            try:
                await self._federation_task
            except asyncio.CancelledError:
                pass
            self._federation_task = None
        if self._federation_server:
            await self._federation_server.stop()
            self._federation_server = None
        self._federation_manager = None

        # Stop cert manager
        if self._cert_manager:
            self._cert_manager.stop()
            self._cert_manager = None

        await self._process_mgr.stop_all()

        for name, control in self._controls.items():
            await control.stop()
        self._controls.clear()

        for name, adapter in self._adapters.items():
            await adapter.drain(timeout=5.0)
            await adapter.stop()
        self._adapters.clear()
        self._mock_config = None
        self._mock_backends.clear()

        if self._span_exporter:
            self._span_exporter.shutdown()
            self._span_exporter = None
        self._circuit = None
        self._taint_registry = self._taint_scanner = self._log_collector = None
        if self._state and self._state.owner_id:
            key = _project_key(self.project_dir)
            if _owners.get(key) is self:
                del _owners[key]
            with state_lock(self.project_dir):
                current = load_state(self.project_dir)
                if current and current.owner_id != self._state.owner_id:
                    return
                self._state.adapters.clear()
                self._state.controls.clear()
                self._state.owner_id = ""
                self._state.owner_pid = 0
                self._state.updated_at = _now_iso()
                save_state(self._state, self.project_dir)

        logger.info("Circuit is down")

    async def slot(self, node_name: str, command: str, env: dict[str, str] | None = None, validate: bool = True, force: bool = False) -> None:
        """Slot a live service into a node's adapter.

        Starts the service process, waits for it to be ready,
        then points the adapter at it.

        Args:
            validate: If True, run runtime interface validation against the node's contract.
        """
        adapter = self._adapters.get(node_name)
        if adapter is None:
            raise ValueError(f"Node '{node_name}' not found in running circuit")

        if adapter.routing and adapter.routing.locked:
            raise RuntimeError(f"Cannot slot into '{node_name}': routing config is locked")

        node = adapter.node
        if node.role == NodeRole.EGRESS:
            raise ValueError(
                f"Cannot slot a live service into egress node '{node_name}'. "
                "Egress nodes represent external services and should use mock configuration."
            )

        # Arbiter trust validation (if configured)
        if self._arbiter_client and node.data_access and not force:
            from baton.arbiter import DeclarationGapResult
            trust = await self._arbiter_client.get_trust_score(node_name)
            if trust and trust.is_low_trust_authoritative:
                raise ValueError(
                    f"Cannot slot into '{node_name}': low trust ({trust.score:.2f}) "
                    f"on authoritative node. Use --force to override."
                )
            gap = await self._arbiter_client.check_declaration_gap(
                node_name,
                declared_reads=list(node.data_access.reads),
                declared_writes=list(node.data_access.writes),
            )
            if gap.has_gap:
                record_event(
                    self.project_dir, EventType.VALIDATION_FAILED, node_name,
                    detail=f"declaration gap: {gap.unauthorized_tiers}",
                )
                raise ValueError(
                    f"Declaration gap for [{node_name}]: unauthorized tiers {gap.unauthorized_tiers}"
                )

        service_port = service_port_for(node.port)

        env = dict(env or {})
        env["BATON_SERVICE_PORT"] = str(service_port)
        env["BATON_NODE_NAME"] = node_name
        env["BATON_CONTROL_PORT"] = str(node.management_port)

        info = await self._process_mgr.start(
            node_name, command, env=env,
            log_handler=self._log_collector.handler if self._log_collector else None,
        )

        # Wait briefly for the service to start
        await asyncio.sleep(0.5)

        # Runtime interface validation (if node has a contract)
        if validate and node.contract and node.proxy_mode == "http":
            from baton.compat import validate_service_runtime
            validation = await validate_service_runtime(
                "127.0.0.1", service_port,
                node.contract, base_dir=self.project_dir,
            )
            if not validation.compatible:
                await self._process_mgr.stop(node_name)
                issues_str = "; ".join(i.detail for i in validation.issues)
                record_event(
                    self.project_dir, EventType.VALIDATION_FAILED, node_name,
                    detail=f"interface validation failed: {issues_str}",
                )
                raise ValueError(
                    f"Service failed interface validation for [{node_name}]: {issues_str}"
                )

        adapter.set_backend(BackendTarget(host="127.0.0.1", port=service_port))

        self._save_service(node_name, ServiceSlot(
            command=command, is_mock=False, pid=info.pid, started_at=_now_iso(),
        ))

        logger.info(f"Slotted service into [{node_name}] (pid={info.pid}, port={service_port})")
        record_event(
            self.project_dir, EventType.DEPLOY, node_name,
            detail=f"slot command={command} port={service_port} pid={info.pid}",
        )

        # Seed canary data if taint analysis is active
        self._seed_taint_data(node_name)

        # Load classification mapping for span enrichment
        if self._arbiter_client and node.openapi_spec:
            from baton.adapter import load_openapi_classifications
            mapping = load_openapi_classifications(node.openapi_spec, base_dir=self.project_dir)
            if mapping:
                adapter.set_classification_mapping(mapping)

    async def swap(self, node_name: str, command: str, env: dict[str, str] | None = None, validate: bool = True) -> None:
        """Hot-swap a service: start new, drain, switch, stop old.

        The new service is running before the old one is removed.

        Args:
            validate: If True, run runtime interface validation against the node's contract.
        """
        adapter = self._adapters.get(node_name)
        if adapter is None:
            raise ValueError(f"Node '{node_name}' not found in running circuit")

        if adapter.routing and adapter.routing.locked:
            raise RuntimeError(f"Cannot swap in '{node_name}': routing config is locked")

        old_pid = self._process_mgr.get_pid(node_name)

        node = adapter.node
        service_port = service_port_for(node.port)

        env = dict(env or {})
        env["BATON_SERVICE_PORT"] = str(service_port)
        env["BATON_NODE_NAME"] = node_name
        env["BATON_CONTROL_PORT"] = str(node.management_port)

        # Start new process under a temp name
        temp_name = f"{node_name}__swap"
        info = await self._process_mgr.start(
            temp_name, command, env=env,
            log_handler=self._log_collector.handler if self._log_collector else None,
        )
        await asyncio.sleep(0.5)

        # Runtime interface validation (if node has a contract)
        if validate and node.contract and node.proxy_mode == "http":
            from baton.compat import validate_service_runtime
            validation = await validate_service_runtime(
                "127.0.0.1", service_port,
                node.contract, base_dir=self.project_dir,
            )
            if not validation.compatible:
                await self._process_mgr.stop(temp_name)
                issues_str = "; ".join(i.detail for i in validation.issues)
                record_event(
                    self.project_dir, EventType.VALIDATION_FAILED, node_name,
                    detail=f"swap validation failed: {issues_str}",
                )
                raise ValueError(
                    f"Service failed interface validation for [{node_name}]: {issues_str}"
                )

        # Drain old connections
        await adapter.drain(timeout=10.0)

        # Swap backend
        adapter.set_backend(BackendTarget(host="127.0.0.1", port=service_port))

        # Stop old process
        if old_pid is not None:
            await self._process_mgr.stop(node_name)

        # Move temp process to the real name
        if temp_name in self._process_mgr._processes:
            self._process_mgr._processes[node_name] = self._process_mgr._processes.pop(temp_name)

        self._save_service(node_name, ServiceSlot(
            command=command, is_mock=False, pid=info.pid, started_at=_now_iso(),
        ))

        logger.info(f"Swapped service in [{node_name}] (new pid={info.pid})")
        record_event(
            self.project_dir, EventType.SWAP, node_name,
            detail=f"hot-swap command={command} pid={info.pid}",
        )

    async def slot_mock(self, node_name: str) -> None:
        """Replace a live service with nothing (adapter returns 503)."""
        adapter = self._adapters.get(node_name)
        if adapter is None:
            raise ValueError(f"Node '{node_name}' not found in running circuit")

        await self._process_mgr.stop(node_name)
        adapter.set_backend(BackendTarget())

        self._save_service(node_name, ServiceSlot())

    async def slot_ab(
        self,
        node_name: str,
        command_a: str,
        command_b: str,
        split: tuple[int, int] = (80, 20),
    ) -> None:
        """Start two instances and configure weighted routing.

        Instance ports use the node's bounded service-port allocation.
        """
        adapter = self._adapters.get(node_name)
        if adapter is None:
            raise ValueError(f"Node '{node_name}' not found in running circuit")

        if adapter.routing and adapter.routing.locked:
            raise RuntimeError(f"Cannot slot_ab into '{node_name}': routing config is locked")

        node = adapter.node
        port_a = service_port_for(node.port)
        port_b = service_port_for(node.port, instance=1)

        env_a = {
            "BATON_SERVICE_PORT": str(port_a),
            "BATON_NODE_NAME": node_name,
            "BATON_CONTROL_PORT": str(node.management_port),
        }
        env_b = {
            "BATON_SERVICE_PORT": str(port_b),
            "BATON_NODE_NAME": node_name,
            "BATON_CONTROL_PORT": str(node.management_port),
        }

        key_a = f"{node_name}__a"
        key_b = f"{node_name}__b"

        _log_h = self._log_collector.handler if self._log_collector else None
        info_a = await self._process_mgr.start(key_a, command_a, env=env_a, log_handler=_log_h)
        info_b = await self._process_mgr.start(key_b, command_b, env=env_b, log_handler=_log_h)
        await asyncio.sleep(0.5)

        from baton.routing import ab_split
        config = ab_split("127.0.0.1", port_a, port_b, pct_a=split[0])
        self._save_service(node_name, ServiceSlot(
            command=f"{command_a} | {command_b}", is_mock=False, pid=info_a.pid, started_at=_now_iso(),
        ), route=config)

        logger.info(
            f"Slotted A/B into [{node_name}] "
            f"(a={info_a.pid}:{port_a}, b={info_b.pid}:{port_b}, split={split})"
        )

    async def route_ab(
        self,
        node_name: str,
        command_b: str,
        split: tuple[int, int] = (80, 20),
    ) -> None:
        """Add a second instance to an existing service and configure weighted routing.

        Reuses the already-running service as instance A. Starts command_b as instance B.
        If no service is running, raises ValueError.
        """
        adapter = self._adapters.get(node_name)
        if adapter is None:
            raise ValueError(f"Node '{node_name}' not found in running circuit")

        if adapter.routing and adapter.routing.locked:
            raise RuntimeError(f"Cannot route_ab on '{node_name}': routing config is locked")

        node = adapter.node
        port_a = service_port_for(node.port)

        # Verify instance A is running
        if not self._process_mgr.is_running(node_name) and not adapter.backend.is_configured:
            raise ValueError(
                f"No service running on '{node_name}'. Use 'baton slot' first, "
                "or use 'slot_ab' to start both instances."
            )

        # If service is running under the base name, move it to __a key
        if self._process_mgr.is_running(node_name):
            key_a = f"{node_name}__a"
            if node_name in self._process_mgr._processes:
                self._process_mgr._processes[key_a] = self._process_mgr._processes.pop(node_name)

        port_b = service_port_for(node.port, instance=1)
        env_b = {
            "BATON_SERVICE_PORT": str(port_b),
            "BATON_NODE_NAME": node_name,
            "BATON_CONTROL_PORT": str(node.management_port),
        }

        key_b = f"{node_name}__b"
        info_b = await self._process_mgr.start(
            key_b, command_b, env=env_b,
            log_handler=self._log_collector.handler if self._log_collector else None,
        )
        await asyncio.sleep(0.5)

        from baton.routing import ab_split
        config = ab_split("127.0.0.1", port_a, port_b, pct_a=split[0])
        self._save_service(node_name, route=config)

        logger.info(
            f"Route A/B on [{node_name}] (a=:{port_a}, b={info_b.pid}:{port_b}, split={split})"
        )

    def _save_service(
        self, name: str, service: ServiceSlot | None = None, *, route: RoutingConfig | None = None,
    ) -> None:
        with self._routing_lock, state_lock(self.project_dir):
            state = self._latest_state()
            adapter = state.adapters[name]
            adapter.status = NodeStatus.ACTIVE
            if service is not None:
                adapter.service = service
                if service.is_mock:
                    adapter.status = NodeStatus.LISTENING
                    state.live_nodes = [n for n in state.live_nodes if n != name]
                elif name not in state.live_nodes:
                    state.live_nodes.append(name)
                state.collapse_level = self._compute_collapse_level(state)
            self._save_routes(state, {name: route} if route else {})

    def _check_nodes(
        self, spec: CircuitSpec, state: CircuitState, *, removing: set[str] | None = None,
    ) -> None:
        names = {node.name for node in spec.nodes}
        running = names | (removing or set())
        if (
            running != self._adapters.keys() or running != self._controls.keys()
            or names != state.adapters.keys() or names != state.controls.keys()
        ):
            raise RuntimeError("Incomplete running circuit")
        for name in names:
            if not self._adapters[name].is_running or not self._controls[name].is_running:
                raise RuntimeError(f"Listener for '{name}' is not serving")
            if self._adapters[name].node.name != name or state.adapters[name].node_name != name:
                raise RuntimeError(f"Wrong adapter for '{name}'")
            if self._controls[name].endpoint != state.controls[name]:
                raise RuntimeError(f"Wrong control endpoint for '{name}'")

    def _latest_state(self) -> CircuitState:
        """Called under state_lock. Never merge a different owner's snapshot."""
        state = load_state(self.project_dir)
        if not self._state or not state or not state.owner_id or state.owner_id != self._state.owner_id:
            raise RuntimeError("Circuit owner changed or state missing")
        if any(
            name not in self._controls or self._controls[name].commit_routing is None
            for name in state.adapters
        ):
            raise RuntimeError("Circuit control is unavailable")
        return state

    def _publish(self, state: CircuitState) -> None:
        # Keep references returned by up/apply current, but only after a successful save.
        if self._state:
            self._state.circuit_name = state.circuit_name
            self._state.adapters = state.adapters
            self._state.controls = state.controls
            self._state.live_nodes = state.live_nodes
            self._state.collapse_level = state.collapse_level
            self._state.updated_at = state.updated_at

    def _save_routes(
        self, state: CircuitState, changes: dict[str, RoutingConfig | None], *,
        lock_only: bool = False, spec: CircuitSpec | None = None,
    ) -> None:
        """Preflight the entire batch, then persist before publishing to traffic.

        The caller holds both locks. No await or other writer can intervene
        between validating the adapter guards and invoking their setters.
        """
        for name, route in changes.items():
            adapter = self._adapters.get(name)
            if adapter is None or name not in state.adapters:
                raise ValueError(f"Node '{name}' not found in running circuit")
            if not lock_only and adapter.routing and adapter.routing.locked:
                raise RuntimeError(f"Routing config for '{name}' is locked")
            state.adapters[name].routing_config = route.model_dump() if route else None

        state.updated_at = _now_iso()
        if spec is None:
            save_state(state, self.project_dir)
        else:
            with staged_circuit_spec(spec, self.project_dir):
                save_state(state, self.project_dir)
        for name, route in changes.items():
            adapter = self._adapters[name]
            if lock_only:
                adapter._routing = route
            elif route is None:
                adapter.clear_routing()
            else:
                adapter.set_routing(route)
        self._publish(state)

    def _change_route(self, name: str, action: str, route: RoutingConfig | None = None) -> None:
        with self._routing_lock, state_lock(self.project_dir):
            if not self._circuit or name not in self._adapters:
                raise ValueError(f"Node '{name}' not found in running circuit")
            state = self._latest_state()
            self._check_nodes(self._circuit, state)
            lock_only = action in ("lock", "unlock")
            if lock_only:
                current = self._adapters[name].routing
                if current is None:
                    raise ValueError(f"No routing config to {action} on '{name}'")
                route = current.model_copy(update={"locked": action == "lock"})
            self._save_routes(state, {name: route}, lock_only=lock_only)

    def set_routing(self, node_name: str, config: RoutingConfig) -> None:
        self._change_route(node_name, "set", config)

    def clear_routing(self, node_name: str) -> None:
        self._change_route(node_name, "clear")

    def lock_routing(self, node_name: str) -> None:
        self._change_route(node_name, "lock")

    def unlock_routing(self, node_name: str) -> None:
        self._change_route(node_name, "unlock")

    def _owner_command(self, node: str, data: dict) -> None:
        if not self._state or not self._circuit or data.get("owner_id") != self._state.owner_id:
            raise ValueError("Circuit owner changed")
        if data.get("project") != list(_project_key(self.project_dir)):
            raise ValueError("Wrong project directory")
        action = data.get("action")
        if action == "apply":
            spec = CircuitSpec.model_validate(data.get("circuit"))
            reason = _restart_reason(self._circuit, spec, self._state, data.get("security_digest"))
            if reason:
                raise ValueError(reason)
            config = CircuitConfig(**spec.model_dump(), routing=data.get("routing"))
            _validate_routes(spec, config.routing)
            self._apply_routes(config)
        elif action == "set":
            self.set_routing(node, RoutingConfig.model_validate(data.get("route")))
        elif action in ("clear", "lock", "unlock"):
            self._change_route(node, action)
        else:
            raise ValueError("Unknown routing command")

    def _apply_routes(self, config: CircuitConfig) -> None:
        with self._routing_lock, state_lock(self.project_dir):
            state = self._latest_state()
            desired = config.to_circuit_spec()
            self._check_nodes(desired, state)
            changes = _routing_changes(config.routing, state, self._adapters)
            if self._circuit != desired:
                self._save_routes(state, changes, spec=desired)
                self._publish_spec(desired)
            elif changes:
                self._save_routes(state, changes)
            else:
                self._publish(state)

    def _publish_spec(self, desired: CircuitSpec) -> None:
        self._circuit = desired
        for node in desired.nodes:
            adapter = self._adapters[node.name]
            if adapter.node.metadata != node.metadata:
                # Keep the bound host override and the protocol's view in sync.
                adapter._node = adapter.node.model_copy(update={"metadata": node.metadata})
                adapter._protocol_ctx.node = adapter.node

    async def start_canary(
        self,
        node_name: str,
        command: str,
        canary_pct: int = 10,
        **controller_opts,
    ) -> "CanaryController":
        """Start a canary deployment with automatic promotion/rollback.

        Starts the canary instance on a distinct bounded service port, configures canary routing
        at the initial percentage, and returns a running CanaryController.
        """
        from baton.canary import CanaryController
        from baton.routing import canary as canary_routing

        adapter = self._adapters.get(node_name)
        if adapter is None:
            raise ValueError(f"Node '{node_name}' not found in running circuit")

        if adapter.routing and adapter.routing.locked:
            raise RuntimeError(f"Cannot start canary on '{node_name}': routing config is locked")

        node = adapter.node

        # Stable already runs on this bounded service port from a previous slot.
        port_stable = service_port_for(node.port)

        # Verify stable instance is running
        if not self._process_mgr.is_running(node_name) and not adapter.backend.is_configured:
            raise ValueError(
                f"No service running on '{node_name}'. Use 'baton slot' first."
            )

        # Move existing process to __stable key
        if self._process_mgr.is_running(node_name):
            key_stable = f"{node_name}__stable"
            if node_name in self._process_mgr._processes:
                self._process_mgr._processes[key_stable] = self._process_mgr._processes.pop(node_name)

        # Start canary instance
        port_canary = service_port_for(node.port, instance=1)
        env = {
            "BATON_SERVICE_PORT": str(port_canary),
            "BATON_NODE_NAME": node_name,
            "BATON_CONTROL_PORT": str(node.management_port),
        }
        key_canary = f"{node_name}__canary"
        await self._process_mgr.start(
            key_canary, command, env=env,
            log_handler=self._log_collector.handler if self._log_collector else None,
        )
        await asyncio.sleep(0.5)

        # Set initial canary routing
        config = canary_routing("127.0.0.1", port_stable, port_canary, canary_pct=canary_pct)
        self._save_service(node_name, route=config)

        record_event(
            self.project_dir, EventType.CANARY_START, node_name,
            detail=f"canary_pct={canary_pct} command={command}",
        )

        controller = CanaryController(
            adapter, node_name, self, project_dir=self.project_dir,
            **controller_opts,
        )
        return controller

    async def restart_service(self, node_name: str) -> None:
        """Restart the service in a node (used by custodian)."""
        if self._state and node_name in self._state.adapters:
            service = self._state.adapters[node_name].service
            if service.command and not service.is_mock:
                await self.slot(node_name, service.command)

    async def _apply_via_provider(self, config: CircuitConfig) -> CircuitState:
        """Delegate apply to a deployment provider (non-local)."""
        from baton.providers import create_provider
        from baton.schemas import DeploymentTarget

        spec = config.to_circuit_spec()
        provider = create_provider(config.deploy.provider)
        target = DeploymentTarget(
            provider=config.deploy.provider,
            region=config.deploy.region,
            namespace=config.deploy.namespace,
            config={
                "project_dir": str(self.project_dir),
                "project": config.deploy.project,
                **({"build": "true"} if config.deploy.build else {}),
                **({"image_template": config.deploy.image} if config.deploy.image else {}),
            },
        )
        state = await provider.deploy(spec, target)
        self._state = state
        save_state(state, self.project_dir)
        return state

    async def _start_services(self, config: CircuitConfig, ssl_ctx) -> None:
        # Wire taint analysis if enabled
        if config.taint.enabled:
            self._setup_taint(config)

        # Initialize Arbiter client if configured
        if config.arbiter.api_endpoint:
            from baton.arbiter import ArbiterClient
            self._arbiter_client = ArbiterClient(config.arbiter.api_endpoint)
            logger.info(f"Arbiter client configured: {config.arbiter.api_endpoint}")

        # Start certificate manager if auto_rotate is enabled
        if ssl_ctx and config.security.tls.auto_rotate:
            self._start_cert_manager(config, ssl_ctx)

        # Start federation if configured
        if config.federation.enabled:
            await self._start_federation(config)

        # Start audit sidecar if configured
        if config.audit_channel.port:
            from baton.audit_sidecar import AuditSidecar
            self._audit_sidecar = AuditSidecar(port=config.audit_channel.port)
            await self._audit_sidecar.start()

        # Start Arbiter span forwarder if configured
        if config.arbiter.endpoint and config.arbiter.forward_spans:
            from baton.arbiter_exporter import ArbiterSpanForwarder
            self._arbiter_forwarder = ArbiterSpanForwarder(config.arbiter.endpoint)
            self._arbiter_forwarder_task = asyncio.create_task(self._arbiter_forwarder.run())

    async def apply(self, config: CircuitConfig, adapter_host: str = "127.0.0.1") -> CircuitState:
        """Boot locally, or converge the complete running circuit."""
        if config.deploy.provider != "local":
            return await self._apply_via_provider(config)

        desired = config.to_circuit_spec()
        _validate_routes(desired, config.routing)
        if self._circuit is None or self._state is None:
            current = load_state(self.project_dir)
            if current and (current.adapters or current.owner_id) and (
                local_owner(self.project_dir) or other_owner_alive(current)
            ):
                await request_routing(self.project_dir, current, "apply", config=config)
                result = load_state(self.project_dir)
                if not result or result.owner_id != current.owner_id:
                    raise RuntimeError("Circuit owner changed")
                return result
            return await self._boot(config, adapter_host, apply=True)

        if self._state.security_digest != _security_digest(config):
            raise ValueError("Security settings changed. Restart the circuit to apply them.")
        if _same_topology(self._circuit, desired):
            self._apply_routes(config)
            return self._state

        self._check_nodes(self._circuit, self._state)
        actions = _compute_convergence_actions(config, desired, self._state, self._circuit)
        reboot = any(action == "reboot" for action, _ in actions)
        removed = {data["node_name"] for action, data in actions if action == "remove_node"}
        added = [data["node"] for action, data in actions if action == "add_node"]
        for name, adapter in self._adapters.items():
            if adapter.routing and adapter.routing.locked and (
                reboot or name in removed or config.routing.get(name) != adapter.routing
            ):
                raise RuntimeError(f"Routing config for '{name}' is locked")
        if reboot:
            await self.down()
            return await self._boot(config, adapter_host, apply=True)

        # Stage additional listeners without disturbing existing traffic.
        try:
            for node in added:
                await self._start_node(
                    node, desired, config, adapter_host, _build_ssl_context(config.security.tls),
                )
            with self._routing_lock, state_lock(self.project_dir):
                state = self._latest_state()
                state.circuit_name = desired.name
                if state.adapters.keys() != self._state.adapters.keys() or state.controls != self._state.controls:
                    raise RuntimeError("Incomplete saved circuit")
                for node in added:
                    state.adapters[node.name] = AdapterState(node_name=node.name, status=NodeStatus.LISTENING)
                    state.controls[node.name] = self._controls[node.name].endpoint
                for name in removed:
                    route = self._adapters[name].routing
                    if route and route.locked:
                        raise RuntimeError(f"Routing config for '{name}' is locked")
                    del state.adapters[name]
                    del state.controls[name]
                    state.live_nodes = [n for n in state.live_nodes if n != name]
                self._check_nodes(desired, state, removing=removed)
                changes = _routing_changes(config.routing, state, self._adapters)
                self._save_routes(state, changes, spec=desired)
        except BaseException:
            for node in added:
                await self._stop_node(node.name)
            raise

        self._publish_spec(desired)
        for node in desired.nodes:
            self._controls[node.name].commit_routing = self._owner_command
            self._adapters[node.name].set_policy(_resolve_node_policy(desired, node.name))
        for name in removed:
            await self._stop_node(name)
        self._check_nodes(desired, self._state)
        return self._state

    async def _stop_node(self, name: str) -> None:
        control = self._controls.pop(name, None)
        if control:
            control.commit_routing = None
            await control.stop()
        adapter = self._adapters.pop(name, None)
        if adapter:
            await adapter.drain(timeout=5.0)
            await adapter.stop()
        if self._process_mgr.is_running(name):
            await self._process_mgr.stop(name)

    def _compute_collapse_level(self, state: CircuitState) -> CollapseLevel:
        total = len(state.adapters)
        live = len(state.live_nodes)
        if live == 0:
            return CollapseLevel.FULL_MOCK
        elif live == total:
            return CollapseLevel.FULL_LIVE
        else:
            return CollapseLevel.PARTIAL

    def _start_cert_manager(self, config: CircuitConfig, ssl_ctx) -> None:
        """Start the CertificateManager for auto-rotation."""
        from baton.certs import CertificateManager

        tls = config.security.tls
        if not tls.cert or not tls.key:
            logger.warning("auto_rotate enabled but no cert/key paths configured")
            return

        self._cert_manager = CertificateManager(
            ssl_context=ssl_ctx,
            cert_path=tls.cert,
            key_path=tls.key,
            check_interval=tls.rotate_check_interval_s,
            warning_days=tls.warning_days,
            critical_days=tls.critical_days,
        )
        # Do initial check
        self._cert_manager.check_now()
        logger.info(f"Certificate manager started (interval={tls.rotate_check_interval_s}s)")

    async def _start_federation(self, config: CircuitConfig) -> None:
        """Start the FederationServer and FederationManager."""
        from baton.federation import FederationManager, FederationServer

        fed = config.federation
        if not fed.identity:
            logger.warning("Federation enabled but no identity configured")
            return

        self._federation_server = FederationServer(
            identity=fed.identity,
            get_local_state=lambda: self._state,
        )
        await self._federation_server.start()

        self._federation_manager = FederationManager(
            config=fed,
            server=self._federation_server,
            get_local_state=lambda: self._state,
        )
        self._federation_task = asyncio.create_task(self._federation_manager.run())
        logger.info(f"Federation started (peers={[p.name for p in fed.peers]})")

    def _setup_taint(self, config: CircuitConfig) -> None:
        """Set up taint analysis: registry, scanner, and wire into adapters."""
        from baton.taint import TaintRegistry, TaintScanner

        self._taint_registry = TaintRegistry(project_dir=self.project_dir)
        self._taint_scanner = TaintScanner(self._taint_registry)

        for adapter in self._adapters.values():
            adapter.set_taint_scanner(self._taint_scanner)

        if self._log_collector:
            self._log_collector._taint_scanner = self._taint_scanner

        logger.info("Taint analysis enabled")

    def _seed_taint_data(self, node_name: str) -> None:
        """Seed canary data for a newly-slotted service.

        Computes allowed boundary from circuit topology: the seed node
        plus its direct neighbors (both outgoing and incoming edges).
        """
        if self._taint_registry is None or self._circuit is None:
            return

        from baton.taint import CanaryGenerator

        generator = CanaryGenerator()
        canaries = generator.generate_set(node_name)

        # Allowed boundary: the node itself + its topological neighbors
        neighbors = set(self._circuit.neighbors(node_name))
        dependents = set(self._circuit.dependents(node_name))
        allowed = {node_name} | neighbors | dependents

        for datum in canaries:
            self._taint_registry.register(datum, allowed)

        # Rebuild scanner pattern with new fingerprints
        if self._taint_scanner:
            self._taint_scanner.rebuild_pattern()

        logger.info(
            f"Seeded {len(canaries)} canary data points for [{node_name}] "
            f"(boundary: {sorted(allowed)})"
        )


def _restart_reason(
    current: CircuitSpec, desired: CircuitSpec, state: CircuitState, security_digest: str | None,
) -> str:
    if state.security_digest != security_digest:
        return "Security settings changed. Restart the circuit to apply them."
    if not _same_topology(current, desired):
        return "Running topology differs. Restart the circuit to change topology."
    return ""


def _node_topology(node: NodeSpec) -> dict:
    return node.model_dump(exclude={"metadata"})


def _same_topology(current: CircuitSpec, desired: CircuitSpec) -> bool:
    return (
        current.name == desired.name and current.version == desired.version
        and {n.name: _node_topology(n) for n in current.nodes}
        == {n.name: _node_topology(n) for n in desired.nodes}
        and {(e.source, e.target): e for e in current.edges}
        == {(e.source, e.target): e for e in desired.edges}
    )


def _validate_routes(spec: CircuitSpec, routes: dict[str, RoutingConfig]) -> None:
    names = {node.name for node in spec.nodes}
    for name in routes:
        if name not in names:
            raise ValueError(f"Node '{name}' not found in circuit")


def _routing_changes(
    routes: dict[str, RoutingConfig], state: CircuitState, adapters: dict[str, Adapter] | None = None,
) -> dict[str, RoutingConfig | None]:
    changes = {}
    for name, saved in state.adapters.items():
        desired = routes.get(name)
        desired_dump = desired.model_dump() if desired else None
        if saved.routing_config != desired_dump or (adapters is not None and adapters[name].routing != desired):
            changes[name] = desired
    return changes


def _compute_convergence_actions(
    config: CircuitConfig,
    desired: CircuitSpec,
    current_state: CircuitState | None,
    current_circuit: CircuitSpec | None,
) -> list[tuple[str, dict]]:
    """Compute the actions needed to converge from current state to desired config.

    Returns a list of (action_type, data) tuples.
    """
    actions: list[tuple[str, dict]] = []

    # No running state -> full boot
    if current_state is None or (not current_state.adapters and not current_state.owner_id):
        actions.append(("boot", {}))
        return actions

    if current_circuit is None:
        actions.append(("boot", {}))
        return actions

    # Build lookup tables
    current_nodes_by_name = {n.name: n for n in current_circuit.nodes}
    desired_nodes_by_name = {n.name: n for n in desired.nodes}
    current_node_names = set(current_nodes_by_name.keys())
    desired_node_names = set(desired_nodes_by_name.keys())

    current_specs = {(e.source, e.target): e for e in current_circuit.edges}
    current_edges = set(current_specs)
    desired_edges = {(e.source, e.target) for e in desired.edges}

    new_nodes = desired_node_names - current_node_names
    removed_nodes = current_node_names - desired_node_names
    common_nodes = current_node_names & desired_node_names

    # Check for changed nodes (same name but different port/mode/role)
    for name in common_nodes:
        cur = current_nodes_by_name[name]
        des = desired_nodes_by_name[name]
        if _node_topology(cur) != _node_topology(des):
            actions.append(("reboot", {}))
            return actions
        if cur.metadata != des.metadata:
            actions.append(("update_metadata", {"node_name": name}))

    # Check for port conflicts: new node's port collides with existing
    current_ports = {current_nodes_by_name[n].port for n in common_nodes}
    for name in new_nodes:
        if desired_nodes_by_name[name].port in current_ports:
            actions.append(("reboot", {}))
            return actions

    # Incremental node changes
    for name in removed_nodes:
        actions.append(("remove_node", {"node_name": name}))

    for name in new_nodes:
        actions.append(("add_node", {"node": desired_nodes_by_name[name]}))

    # Edge changes
    removed_edge_set = current_edges - desired_edges
    for src, tgt in removed_edge_set:
        actions.append(("remove_edge", {"source": src, "target": tgt}))
    for edge in desired.edges:
        if current_specs.get((edge.source, edge.target)) != edge:
            actions.append(("add_edge", {"edge": edge, "source": edge.source, "target": edge.target}))

    for name, route in _routing_changes(config.routing, current_state).items():
        if route is None:
            actions.append(("clear_routing", {"node_name": name}))
        else:
            actions.append(("update_routing", {"node_name": name, "routing_config": route}))

    return actions
