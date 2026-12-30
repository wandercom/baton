"""Circuit collapse algorithm.

Compresses the circuit by replacing non-live nodes with a single MockServer
process that serves all their contracts simultaneously.
"""

from __future__ import annotations

import logging
from pathlib import Path

from baton.adapter import BackendTarget
from baton.mock import MockServer, load_routes
from baton.schemas import CircuitSpec, NodeRole, service_port_for

logger = logging.getLogger(__name__)


def build_mock_server(
    circuit: CircuitSpec,
    live_nodes: set[str],
    project_dir: str | Path = ".",
) -> MockServer:
    """Build a MockServer for all non-live nodes.

    For each mocked node:
    - If it has a contract, load routes from the spec
    - Otherwise, add default health/status routes

    Use the same per-circuit port allocation as the adapters.
    """
    mock = MockServer()
    backends = compute_mock_backends(circuit, live_nodes)
    for node in circuit.nodes:
        if node.name not in backends:
            continue

        service_port = backends[node.name].port

        if node.contract:
            spec_path = str(Path(project_dir) / node.contract)
            routes = load_routes(spec_path)
            if routes:
                mock.add_routes(service_port, routes)
                logger.info(
                    f"Mock [{node.name}] loaded {len(routes)} routes "
                    f"from {node.contract} on port {service_port}"
                )
            else:
                mock.add_default_routes(service_port)
                logger.info(f"Mock [{node.name}] using defaults on port {service_port}")
        else:
            mock.add_default_routes(service_port)
            logger.info(f"Mock [{node.name}] using defaults on port {service_port}")

    return mock


def compute_mock_backends(
    circuit: CircuitSpec,
    live_nodes: set[str],
) -> dict[str, BackendTarget]:
    """Compute backend targets for mocked nodes.

    Returns a mapping of node_name -> BackendTarget pointing to the
    mock server's port for that node.
    """
    # Egress nodes are always mocked regardless of live_nodes
    effective_live = live_nodes - {n.name for n in circuit.egress_nodes}

    return {
        name: target
        for name, target in compute_collapse_backends(circuit, effective_live).items()
        if name not in effective_live
    }


def compute_collapse_backends(
    circuit: CircuitSpec,
    live_nodes: set[str],
) -> dict[str, BackendTarget]:
    """Give live services first choice of ports, independent of declaration order."""
    used = {port for node in circuit.nodes for port in (node.port, node.management_port)}
    backends: dict[str, BackendTarget] = {}
    for node in sorted(circuit.nodes, key=lambda n: (n.name not in live_nodes, n.port)):
        instance = 0
        service_port = service_port_for(node.port)
        while service_port in used:
            instance += 1
            service_port = service_port_for(node.port, instance)

        used.add(service_port)
        backends[node.name] = BackendTarget(host="127.0.0.1", port=service_port)

    return backends
