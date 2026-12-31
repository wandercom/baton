"""Canary controller -- automated promotion and rollback.

Follows the custodian pattern: async loop, periodic evaluation, stop/start.
Compares canary vs stable per-target metrics and promotes or rolls back.
"""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Protocol

from baton.adapter import Adapter
from baton.dora import EventType, record_event
from baton.schemas import CircuitState, RoutingConfig, RoutingStrategy, RoutingTarget

logger = logging.getLogger(__name__)

DEFAULT_PROMOTE_STEPS = [10, 25, 50, 100]

_Endpoint = tuple[str, int]


def centroid_select(candidates: dict[str, tuple[float, float, float]]) -> str | None:
    """Select the candidate closest to the ensemble centroid.

    Paper 19 (Ensemble Gravity): Centroid-based selection closes 48.9% of the
    coordination gap -- 5.4x better than state injection. For canary evaluation,
    this selects the variant whose metrics are closest to the ensemble average.

    Args:
        candidates: dict of name -> (error_rate, p99_latency_ms, throughput)

    Returns:
        Name of the candidate closest to centroid, or None if empty.
    """
    if not candidates:
        return None
    if len(candidates) == 1:
        return next(iter(candidates))

    # Compute centroid
    n = len(candidates)
    centroid = [0.0, 0.0, 0.0]
    for err, lat, thr in candidates.values():
        centroid[0] += err / n
        centroid[1] += lat / n
        centroid[2] += thr / n

    # Find closest to centroid (Euclidean distance, normalized)
    # Normalize each dimension by range to prevent latency dominating
    ranges = [0.0, 0.0, 0.0]
    vals = list(candidates.values())
    for dim in range(3):
        dim_vals = [v[dim] for v in vals]
        ranges[dim] = max(dim_vals) - min(dim_vals) if len(dim_vals) > 1 else 1.0
        if ranges[dim] == 0:
            ranges[dim] = 1.0

    best_name = None
    best_dist = float("inf")
    for name, (err, lat, thr) in candidates.items():
        dist = sum(
            ((v - c) / r) ** 2
            for v, c, r in zip([err, lat, thr], centroid, ranges)
        )
        if dist < best_dist:
            best_dist = dist
            best_name = name

    return best_name


class CanaryLifecycle(Protocol):
    """Protocol for lifecycle actions the canary controller can invoke."""

    def set_routing(self, node_name: str, config: RoutingConfig) -> None: ...


def _unique_target(routing: RoutingConfig, endpoint: _Endpoint) -> RoutingTarget | None:
    matches = [t for t in routing.targets if (t.host, t.port) == endpoint]
    return matches[0] if len(matches) == 1 else None


def _rollout_endpoints(
    routing: RoutingConfig | None,
) -> tuple[_Endpoint | None, _Endpoint] | None:
    if routing is None or routing.strategy != RoutingStrategy.CANARY:
        return None

    canary = next((t for t in routing.targets if t.name == "canary"), None)
    others = [t for t in routing.targets if t.name != "canary"]
    stable = next((t for t in others if t.name == "stable"), None)
    if stable is None and len(others) == 1:
        stable = others[0]
    if canary is not None and not others:
        # The missing-stable contract still requires the original canary.
        return None, (canary.host, canary.port)
    if stable is None or canary is None:
        return None

    # Named roles identify the pair even if an extra target shares an address.
    # Check for aliases on the live route when making a decision.
    stable_endpoint = (stable.host, stable.port)
    canary_endpoint = (canary.host, canary.port)
    if stable_endpoint == canary_endpoint:
        return None
    return stable_endpoint, canary_endpoint


class CanaryController:
    """Automated canary promotion/rollback controller.

    Usage:
        controller = CanaryController(adapter, "api", lifecycle)
        task = asyncio.create_task(controller.run())
        ...
        controller.stop()
        await task
    """

    def __init__(
        self,
        adapter: Adapter,
        node_name: str,
        lifecycle: CanaryLifecycle,
        *,
        project_dir: str | Path | None = None,
        error_threshold: float = 5.0,
        latency_threshold: float = 500.0,
        promote_steps: list[int] | None = None,
        eval_interval: float = 30.0,
        min_requests: int = 20,
    ):
        self._adapter = adapter
        self._endpoints = _rollout_endpoints(adapter.routing)
        self._node_name = node_name
        self._lifecycle = lifecycle
        self._project_dir = project_dir
        self._error_threshold = error_threshold
        self._latency_threshold = latency_threshold
        self._promote_steps = list(promote_steps or DEFAULT_PROMOTE_STEPS)
        self._eval_interval = eval_interval
        self._min_requests = min_requests
        self._running = False
        self._outcome: str = ""  # "promoted", "rolled_back", or ""

    @property
    def outcome(self) -> str:
        return self._outcome

    @property
    def is_running(self) -> bool:
        return self._running

    async def run(self) -> None:
        """Main evaluation loop."""
        self._running = True
        logger.info(f"Canary controller started for [{self._node_name}]")
        while self._running:
            await asyncio.sleep(self._eval_interval)
            if not self._running:
                break
            self._evaluate()
            if not self._running:
                break
        logger.info(
            f"Canary controller stopped for [{self._node_name}] "
            f"(outcome: {self._outcome or 'none'})"
        )

    def stop(self) -> None:
        self._running = False

    def _refresh_adapter(self) -> bool:
        # Applying a topology change can replace even an unchanged node.
        adapters = getattr(self._lifecycle, "adapters", None)
        if isinstance(adapters, Mapping):
            adapter = adapters.get(self._node_name)
            if adapter is None:
                return False
            self._adapter = adapter
        return True

    def _evaluate(self) -> None:
        """Compare canary vs stable metrics. Promote or rollback."""
        if not self._refresh_adapter():
            return
        target_metrics = self._adapter.target_metrics
        canary_m = target_metrics.get("canary")

        if canary_m is None:
            logger.debug(f"[{self._node_name}] No canary metrics yet, skipping")
            return

        if canary_m.requests_total < self._min_requests:
            logger.debug(
                f"[{self._node_name}] Canary has {canary_m.requests_total} requests "
                f"(need {self._min_requests}), skipping"
            )
            return

        # Check error rate
        if canary_m.requests_total > 0:
            error_rate = canary_m.status_5xx / canary_m.requests_total * 100
            if error_rate > self._error_threshold:
                logger.warning(
                    f"[{self._node_name}] Canary error rate {error_rate:.1f}% "
                    f"> threshold {self._error_threshold}%, rolling back"
                )
                if self._project_dir:
                    record_event(
                        self._project_dir, EventType.FAILURE_DETECTED, self._node_name,
                        detail=f"canary error_rate={error_rate:.1f}% threshold={self._error_threshold}%",
                    )
                self._rollback()
                return

        # Check p99 latency
        p99 = canary_m.p99()
        if p99 > self._latency_threshold:
            logger.warning(
                f"[{self._node_name}] Canary p99 {p99:.0f}ms "
                f"> threshold {self._latency_threshold}ms, rolling back"
            )
            if self._project_dir:
                record_event(
                    self._project_dir, EventType.FAILURE_DETECTED, self._node_name,
                    detail=f"canary p99={p99:.0f}ms threshold={self._latency_threshold}ms",
                )
            self._rollback()
            return

        # Looks healthy -- promote to next step
        self._promote()

    def _get_current_canary_weight(self) -> int:
        """Get current canary weight from the adapter's routing config."""
        routing = self._adapter.routing
        if routing is None:
            return 0
        for t in routing.targets:
            if t.name == "canary":
                return t.weight
        return 0

    def _matching_targets(
        self, routing: RoutingConfig,
    ) -> tuple[RoutingTarget | None, RoutingTarget] | None:
        """Resolve the original endpoints on the live, writable canary route."""
        if routing.locked or routing.strategy != RoutingStrategy.CANARY or self._endpoints is None:
            return None
        stable_endpoint, canary_endpoint = self._endpoints
        canary = _unique_target(routing, canary_endpoint)
        if canary is None or canary.name != "canary":
            return None
        stable = _unique_target(routing, stable_endpoint) if stable_endpoint else None
        return stable, canary

    def _promote(self) -> None:
        """Advance canary to the next weight step."""
        routing = self._adapter.routing
        if routing is None:
            return
        targets = self._matching_targets(routing)
        if targets is None:
            logger.error(f"[{self._node_name}] Cannot promote outside the original canary route")
            return
        stable, canary = targets
        # An unchanged canary-only route is already at 100%. It can finish
        # without a write, but a missing endpoint from an original pair cannot.
        if stable is None and (
            len(routing.targets) != 1 or self._endpoints != (None, (canary.host, canary.port))
        ):
            logger.error(f"[{self._node_name}] Missing original stable endpoint")
            return
        current = self._get_current_canary_weight()

        # Find next step > current weight
        next_weight = None
        for step in self._promote_steps:
            if step > current:
                next_weight = step
                break

        if next_weight is None:
            # Already at or past the highest step -- promotion complete
            logger.info(f"[{self._node_name}] Canary promotion complete (at {current}%)")
            self._outcome = "promoted"
            self._running = False
            if self._project_dir:
                record_event(
                    self._project_dir, EventType.CANARY_PROMOTE, self._node_name,
                    detail=f"promotion complete at {current}%",
                )
            return

        if stable is None or stable.name != "stable":
            logger.error(f"[{self._node_name}] Missing stable target in routing config")
            return

        config = RoutingConfig(
            strategy=RoutingStrategy.CANARY,
            targets=[
                RoutingTarget(
                    name="stable",
                    host=stable.host,
                    port=stable.port,
                    weight=100 - next_weight,
                ),
                RoutingTarget(
                    name="canary",
                    host=canary.host,
                    port=canary.port,
                    weight=next_weight,
                ),
            ],
        )
        if not self._write_routing(routing, config):
            return
        logger.info(f"[{self._node_name}] Canary promoted to {next_weight}%")
        if self._project_dir:
            record_event(
                self._project_dir, EventType.CANARY_PROMOTE, self._node_name,
                detail=f"promoted to {next_weight}%",
            )

        if next_weight >= 100:
            self._outcome = "promoted"
            self._running = False

    def _rollback(self) -> None:
        """Revert to 100% stable traffic."""
        self._running = False
        self._outcome = ""
        if not self._refresh_adapter():
            return
        routing = self._adapter.routing
        if routing is None:
            return
        targets = self._matching_targets(routing)
        if targets is None:
            return
        stable, canary = targets
        if stable is None:
            # Preserve the canary-only contract without claiming a routing write.
            if len(routing.targets) == 1:
                logger.error(f"[{self._node_name}] No stable target found for rollback")
                self._outcome = "rolled_back"
            return

        config = RoutingConfig(
            strategy=RoutingStrategy.CANARY,
            targets=[
                stable.model_copy(update={"weight": 100}),
                canary.model_copy(update={"weight": 0}),
            ],
        )
        if not self._write_routing(routing, config):
            return
        logger.info(f"[{self._node_name}] Canary rolled back to 100% stable")
        self._outcome = "rolled_back"
        if self._project_dir:
            record_event(
                self._project_dir, EventType.CANARY_ROLLBACK, self._node_name,
                detail="rolled back to 100% stable",
            )

    def _write_routing(self, routing: RoutingConfig, config: RoutingConfig) -> bool:
        if routing.locked:
            return False

        # The lifecycle replaces the sample window and updates state before saving.
        metrics = self._adapter.target_metrics
        state = getattr(self._lifecycle, "state", None)
        snapshot = None
        if isinstance(state, CircuitState):
            entry = state.adapters.get(self._node_name)
            if entry is not None:
                snapshot = (state, entry, entry.routing_config, state.updated_at)
        try:
            self._lifecycle.set_routing(self._node_name, config)
        except (RuntimeError, ValueError, OSError):
            if self._adapter.routing is config:
                self._adapter.set_routing(routing)
                self._adapter._target_metrics.update(metrics)
                if snapshot is not None:
                    state, entry, previous, updated_at = snapshot
                    entry.routing_config = previous
                    state.updated_at = updated_at
            logger.exception(f"[{self._node_name}] Failed to update canary routing")
            return False
        return True
