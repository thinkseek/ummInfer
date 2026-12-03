#!/usr/bin/env python3
"""P2 hot-reload microkernel primitives for external Python stages.

Strict state/logic separation (RSInfer-style):

* ``StageStateHolder`` owns long-lived resident resources (GPU weights,
  pipelines, streams). A reload never recreates the holder.
* ``ReloadableLogicUnit`` owns one stateless handler loaded from a Python
  module file. Candidates are SHA-256 checked, loaded in an isolated module
  namespace and contract-checked before the atomic pointer swap.
* ``DependencyGraph`` maps changed units through a typed edge closure onto the
  ``L0``..``L4`` action ladder. Any state unit or LAYOUT edge forces
  ``L4_COLD_RESTART`` and a fail-closed refusal.
* ``StageReloadParticipant`` implements the stage side of the two-round
  commit barrier (PREPARE drain -> COMMIT swap / ABORT discard).
* ``TwoRoundReloadCoordinator`` drives the same protocol across participants
  and returns a structured ``ReloadReceipt``.

This module uses the Python standard library only. ZeroMQ/MessagePack live in
the stage transport and the test suite.
"""

from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import Enum, IntEnum
import hashlib
import importlib.util
import inspect
import itertools
import json
from pathlib import Path
import re
import sys
import threading
import time
import uuid
from typing import Any, Callable, Iterable, Iterator


# ---------------------------------------------------------------------------
# Dependency graph and five-rung action ladder
# ---------------------------------------------------------------------------


class EdgeKind(str, Enum):
    """Typed dependency edge. ``LAYOUT`` edges describe memory/topology shape
    and can never be hot-reloaded in place."""

    DATA = "data"
    CALL = "call"
    STATE = "state"
    LAYOUT = "layout"


class ActionRung(IntEnum):
    """Action ladder from an atomic config snapshot to a cold process restart."""

    L0_CONFIG = 0
    L1_CONTROL_PLANE = 1
    L2_LOGIC_RELOAD = 2
    L3_NATIVE_KERNEL = 3
    L4_COLD_RESTART = 4


def coerce_rung(value: Any) -> ActionRung:
    """Accept an ``ActionRung``, an int, or the rung name."""
    if isinstance(value, ActionRung):
        return value
    if isinstance(value, bool):
        raise ValueError(f"invalid rung: {value!r}")
    if isinstance(value, int):
        return ActionRung(value)
    if isinstance(value, str):
        text = value.strip()
        try:
            return ActionRung(int(text))
        except ValueError:
            pass
        try:
            return ActionRung[text]
        except KeyError as exc:
            raise ValueError(f"unknown action rung: {value!r}") from exc
    raise ValueError(f"invalid rung: {value!r}")


@dataclass(frozen=True)
class Edge:
    """One dependency declared by a unit.

    The edge points from the owning unit to ``target`` (the depended-on unit).
    The graph builds reverse dependents for the affected closure.
    """

    kind: EdgeKind
    target: str

    def __post_init__(self) -> None:
        if not isinstance(self.kind, EdgeKind):
            object.__setattr__(self, "kind", EdgeKind(self.kind))
        if not isinstance(self.target, str) or not self.target:
            raise ValueError("Edge.target must be a non-empty unit name")


@dataclass(frozen=True)
class UnitSpec:
    """One managed unit in the reload dependency graph.

    ``kind`` is ``"state"`` (resident resources, never hot-swapped),
    ``"logic"`` (stateless swappable code) or ``"config"`` (snapshot values).
    ``rung_on_change`` is the ladder rung required when this unit itself
    changes.
    """

    name: str
    kind: str = "logic"
    rung_on_change: ActionRung | int = ActionRung.L2_LOGIC_RELOAD
    dependencies: tuple[Edge, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("UnitSpec.name must be a non-empty string")
        if self.kind not in ("state", "logic", "config"):
            raise ValueError(
                f"UnitSpec {self.name!r} kind must be state/logic/config, "
                f"got {self.kind!r}")
        object.__setattr__(self, "rung_on_change", coerce_rung(self.rung_on_change))
        deps = tuple(self.dependencies)
        for edge in deps:
            if not isinstance(edge, Edge):
                raise TypeError("UnitSpec.dependencies must contain Edge values")
        object.__setattr__(self, "dependencies", deps)


@dataclass(frozen=True)
class ReloadPlan:
    """Deterministic result of :meth:`DependencyGraph.plan_reload`."""

    changed_units: tuple[str, ...]
    affected_units: tuple[str, ...]
    rung: ActionRung
    can_hot_reload: bool
    reason: str | None
    requires_drain: bool
    requires_graph_recapture: bool
    plan_sha256: str
    escalations: tuple[str, ...] = ()


class DependencyGraph:
    """Static typed dependency graph with transitive affected closure."""

    def __init__(self, units: Iterable[UnitSpec]):
        self._units: dict[str, UnitSpec] = {}
        for spec in units:
            if not isinstance(spec, UnitSpec):
                raise TypeError("DependencyGraph expects UnitSpec values")
            if spec.name in self._units:
                raise ValueError(f"duplicate unit name: {spec.name}")
            self._units[spec.name] = spec
        self._dependents: dict[str, set[str]] = {name: set() for name in self._units}
        for spec in self._units.values():
            for edge in spec.dependencies:
                if edge.target not in self._units:
                    raise ValueError(
                        f"unit {spec.name!r} edge {edge.kind.value} -> "
                        f"unknown unit {edge.target!r}")
                self._dependents[edge.target].add(spec.name)

    def plan_reload(self, changed_units: Iterable[str]) -> ReloadPlan:
        """Compute the minimal transitive affected closure and the ladder rung.

        The closure is the changed set plus every unit that transitively
        depends on a changed unit (reverse edges). Forward dependencies of a
        changed logic unit are resident state and stay outside the reload
        set. A state unit in the closure or a LAYOUT edge declared by any
        affected unit escalates the plan to ``L4`` and refuses hot reload.
        """
        changed = tuple(dict.fromkeys(str(name) for name in changed_units))
        if not changed:
            raise ValueError("plan_reload requires at least one changed unit")
        for name in changed:
            if name not in self._units:
                raise ValueError(f"unknown changed unit: {name!r}")

        affected_set: set[str] = set(changed)
        stack = list(changed)
        while stack:
            current = stack.pop()
            for dependent in self._dependents[current]:
                if dependent not in affected_set:
                    affected_set.add(dependent)
                    stack.append(dependent)
        affected = tuple(sorted(affected_set))
        changed_sorted = tuple(sorted(changed))

        rung = max(self._units[name].rung_on_change for name in changed)

        escalations: list[str] = []
        for name in affected:
            spec = self._units[name]
            if spec.kind == "state":
                escalations.append(f"state_unit_touched:{name}")
            for edge in spec.dependencies:
                if edge.kind == EdgeKind.LAYOUT:
                    escalations.append(
                        f"layout_edge_touched:{name}->{edge.target}")
        # A unit whose own rung is L4 (e.g. an ABI-major change) is itself a
        # cold-restart trigger even without a state kind or LAYOUT edge. The
        # invariant is rung == L4 => fail-closed refusal.
        if rung >= ActionRung.L4_COLD_RESTART and \
                "rung_on_change_requires_cold_restart" not in escalations:
            escalations.append("rung_on_change_requires_cold_restart")

        if escalations:
            rung = ActionRung.L4_COLD_RESTART
            can_hot = False
            reason = "cold_restart_required"
        else:
            can_hot = True
            reason = None

        requires_drain = can_hot and rung >= ActionRung.L1_CONTROL_PLANE
        requires_graph_recapture = (
            can_hot and rung >= ActionRung.L3_NATIVE_KERNEL)

        fingerprint = {
            "changed": changed_sorted,
            "affected": affected,
            "rung": int(rung),
            "escalations": sorted(escalations),
            "edges": sorted(
                f"{spec.name}:{edge.kind.value}->{edge.target}"
                for spec in self._units.values()
                for edge in spec.dependencies),
        }
        plan_sha = hashlib.sha256(
            json.dumps(fingerprint, sort_keys=True,
                       separators=(",", ":")).encode("utf-8")
        ).hexdigest()

        return ReloadPlan(
            changed_units=changed_sorted,
            affected_units=affected,
            rung=rung,
            can_hot_reload=can_hot,
            reason=reason,
            requires_drain=requires_drain,
            requires_graph_recapture=requires_graph_recapture,
            plan_sha256=plan_sha,
            escalations=tuple(sorted(escalations)))


# ---------------------------------------------------------------------------
# State holder and reloadable logic unit
# ---------------------------------------------------------------------------


class HotReloadError(Exception):
    """Base class for hot-reload protocol failures."""


class CandidateRejected(HotReloadError):
    """A candidate module failed SHA, loading or contract validation."""


def validate_state_request_entry(module: Any, entry_symbol: str = "run_inference") -> None:
    """Contract check for P2 stage logic modules.

    The entry must be callable and accept two positional arguments
    ``(state, request)`` (``*args`` is accepted). A wrong-arity module is
    rejected in PREPARE, before the swap, instead of failing every request
    after COMMIT. Introspection failures on exotic callables are accepted:
    the callable check and the first real request remain the backstop.
    """
    symbol = getattr(module, entry_symbol, None)
    if not callable(symbol):
        raise ValueError(
            f"logic module must define callable {entry_symbol}(state, request)")
    target = getattr(symbol, "__call__", symbol) if inspect.isclass(symbol) else symbol
    try:
        parameters = list(inspect.signature(target).parameters.values())
    except (TypeError, ValueError):
        return
    positional = 0
    for parameter in parameters:
        if parameter.kind in (parameter.POSITIONAL_ONLY,
                              parameter.POSITIONAL_OR_KEYWORD):
            positional += 1
        elif parameter.kind == parameter.VAR_POSITIONAL:
            return
    if inspect.isclass(symbol) and positional > 0:
        # __call__(self, state, request): drop the implicit self.
        positional -= 1
    if positional < 2:
        raise ValueError(
            f"{entry_symbol} must accept (state, request) positional arguments")


def _import_entry_module(
    module_path: str | Path, module_name: str, entry_symbol: str,
    data: bytes | None = None,
) -> tuple[Any, Any, str]:
    """Load one candidate file in an isolated module namespace.

    The unique ``module_name`` gives every incarnation its own module object
    and globals, so swapping the active handler never mutates a previous
    closure's namespace. The verified file bytes are compiled and executed
    directly: a same-path overwrite with same-length content inside one second
    would otherwise let SourceFileLoader reuse a stale ``__pycache__`` entry.
    Returns ``(module, handler, sha256)``.
    """
    path = Path(module_path).expanduser().resolve()
    if not path.is_file():
        raise CandidateRejected(f"logic module file not found: {path}")
    if data is None:
        data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    try:
        source = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise CandidateRejected(
            f"logic module {path.name} is not valid UTF-8: {exc}") from exc

    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise CandidateRejected(f"cannot build import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    # Register before exec so intra-module references see a coherent module;
    # the unique name never collides with the active incarnation.
    sys.modules[module_name] = module
    try:
        exec(compile(source, str(path), "exec"), module.__dict__)
    except Exception as exc:
        sys.modules.pop(module_name, None)
        raise CandidateRejected(
            f"failed to import logic module {path.name}: {exc}") from exc

    symbol = getattr(module, entry_symbol, None)
    if symbol is None:
        sys.modules.pop(module_name, None)
        raise CandidateRejected(
            f"logic module {path.name} has no entry symbol {entry_symbol!r}")
    if inspect.isclass(symbol):
        # A LogicHook class is instantiated with no arguments; its instance is
        # the stateless handler called as handler(state, request).
        try:
            handler = symbol()
        except Exception as exc:
            sys.modules.pop(module_name, None)
            raise CandidateRejected(
                f"entry class {entry_symbol!r} could not be instantiated: {exc}"
            ) from exc
    else:
        handler = symbol
    if not callable(handler):
        sys.modules.pop(module_name, None)
        raise CandidateRejected(
            f"entry symbol {entry_symbol!r} in {path.name} is not callable")
    return module, handler, digest


class StageStateHolder:
    """Resident container for long-lived stage resources.

    The holder instance, its ``state_id`` and ``state_layout_epoch`` are fixed
    for the life of the stage process. Reload transactions swap logic units
    only; ``weights`` (the backend/pipeline object holding GPU memory) is
    never dropped or recreated.
    """

    def __init__(
        self,
        weights: Any = None,
        device: Any = None,
        metadata: dict[str, Any] | None = None,
        *,
        state_id: str | None = None,
        state_layout_epoch: int = 0,
    ):
        self.weights = weights
        self.device = device
        self.metadata: dict[str, Any] = dict(metadata or {})
        self._state_id = state_id or f"state-{uuid.uuid4().hex[:16]}"
        self._state_layout_epoch = int(state_layout_epoch)

    @property
    def state_id(self) -> str:
        return self._state_id

    @property
    def state_layout_epoch(self) -> int:
        return self._state_layout_epoch

    def __repr__(self) -> str:
        return (f"StageStateHolder(state_id={self._state_id!r}, "
                f"layout_epoch={self._state_layout_epoch}, "
                f"weights={type(self.weights).__name__})")


class ReloadableLogicUnit:
    """One atomically swappable stateless handler loaded from a module file.

    Lifecycle: :meth:`stage_candidate` verifies and loads a candidate into a
    private staging slot (the active handler is untouched);
    :meth:`commit_staged` performs the pointer swap and advances
    ``incarnation``; :meth:`abort_staged` discards the candidate and leaves
    the active handler and incarnation unchanged.
    """

    def __init__(
        self,
        name: str,
        entry_symbol: str = "run_inference",
        initial_handler: Callable[..., Any] | None = None,
        contract_validator: Callable[[Any], None] | None = None,
    ):
        self.name = name
        self.entry_symbol = entry_symbol
        self._contract_validator = contract_validator
        self._lock = threading.RLock()
        self._active: Callable[..., Any] | None = initial_handler
        self.incarnation = 1
        self._staged: dict[str, Any] | None = None
        self._load_seq = itertools.count(1)

    @property
    def handler(self) -> Callable[..., Any] | None:
        with self._lock:
            return self._active

    def invoke(self, state: StageStateHolder, request: Any, *args: Any,
               **kwargs: Any) -> Any:
        """Call the active handler with the read-only state handle."""
        handler = self.handler
        if handler is None:
            raise HotReloadError(
                f"logic unit {self.name!r} has no active handler")
        return handler(state, request, *args, **kwargs)

    @staticmethod
    def load_entry_handler(
        module_path: str | Path, entry_symbol: str = "run_inference"
    ) -> Callable[..., Any]:
        """Load one module's entry handler through the isolated loader.

        Used to bootstrap the resident v1 handler from a module file while
        keeping ``incarnation == 1``.
        """
        safe = re.sub(r"[^0-9A-Za-z_]", "_", Path(str(module_path)).stem) or "unit"
        module_name = f"umminfer_hr_bootstrap_{safe}_{uuid.uuid4().hex[:8]}"
        _module, handler, _sha = _import_entry_module(
            module_path, module_name, entry_symbol)
        return handler

    def stage_candidate(
        self,
        module_path: str | Path,
        expected_sha256: str | None = None,
        contract_validator: Callable[[Any], None] | None = None,
        target_incarnation: int | None = None,
    ) -> dict[str, Any]:
        """Verify, load and contract-check a candidate into the staging slot.

        The active handler and incarnation are not modified. Raises
        :class:`CandidateRejected` on any verification/load/contract failure.
        """
        path = Path(module_path)
        try:
            data = path.read_bytes()
        except OSError as exc:
            raise CandidateRejected(
                f"cannot read logic module {module_path}: {exc}") from exc
        digest = hashlib.sha256(data).hexdigest()
        if expected_sha256 is not None and \
                str(expected_sha256).strip().lower() != digest:
            raise CandidateRejected(
                f"sha256 mismatch for {path.name}: expected "
                f"{expected_sha256}, actual {digest}")

        seq = next(self._load_seq)
        safe_name = re.sub(r"[^0-9A-Za-z_]", "_", self.name) or "unit"
        # Process-unique suffix: per-instance seq resets at 1, so the uuid
        # keeps sys.modules keys disjoint across units and incarnations.
        module_name = (
            f"umminfer_hr_candidate_{safe_name}_{seq}_"
            f"{uuid.uuid4().hex[:8]}")
        module, handler, _loaded_digest = _import_entry_module(
            path, module_name, self.entry_symbol, data=data)

        validator = contract_validator or self._contract_validator
        if validator is not None:
            try:
                validator(module)
            except Exception as exc:
                sys.modules.pop(module_name, None)
                raise CandidateRejected(
                    f"contract validator rejected {path.name}: {exc}") from exc

        if target_incarnation is None:
            target_incarnation = self.incarnation + 1
        target_incarnation = int(target_incarnation)
        if target_incarnation <= self.incarnation:
            sys.modules.pop(module_name, None)
            raise CandidateRejected(
                f"target incarnation {target_incarnation} must be strictly "
                f"greater than current {self.incarnation}")

        candidate = {
            "module": module,
            "handler": handler,
            "sha256": digest,
            "path": str(path),
            "module_name": module_name,
            "target_incarnation": target_incarnation,
            "seq": seq,
        }
        with self._lock:
            self._staged = candidate
        return {
            "module_name": module_name,
            "sha256": digest,
            "target_incarnation": target_incarnation,
            "entry_symbol": self.entry_symbol,
        }

    def commit_staged(self, target_incarnation: int | None = None) -> int:
        """Atomically replace the active handler and advance incarnation."""
        with self._lock:
            candidate = self._staged
            if candidate is None:
                raise HotReloadError(
                    f"logic unit {self.name!r} has no staged candidate")
            new_inc = (candidate["target_incarnation"]
                       if target_incarnation is None
                       else int(target_incarnation))
            if new_inc <= self.incarnation:
                raise HotReloadError(
                    f"commit incarnation {new_inc} is not monotonic over "
                    f"{self.incarnation}")
            # Single reference assignment under the unit lock; request threads
            # that already fetched the old handler keep running the old code
            # against its own module globals.
            self._active = candidate["handler"]
            self.incarnation = new_inc
            self._staged = None
            return new_inc

    def abort_staged(self) -> int:
        """Discard the staged candidate. Idempotent; returns current incarnation."""
        with self._lock:
            candidate = self._staged
            self._staged = None
        if candidate is not None:
            sys.modules.pop(candidate["module_name"], None)
        return self.incarnation


# ---------------------------------------------------------------------------
# Two-round commit barrier
# ---------------------------------------------------------------------------


def _ack_message(
    name: str,
    tx_id: str | None,
    phase: str,
    ok: bool,
    incarnation: int,
    state_id: str | None,
    error: str | None = None,
) -> dict[str, Any]:
    return {
        "type": "control_reload_ack",
        "tx_id": tx_id,
        "phase": phase,
        "from_stage": name,
        "ok": bool(ok),
        "incarnation": incarnation,
        # Protocol proof constant: every transaction swaps only a logic
        # pointer; the StageStateHolder and its weights are never touched.
        "weights_preserved": True,
        "state_id": state_id,
        "error": error,
    }


class StageReloadParticipant:
    """One stage's side of the P2 two-round commit barrier.

    Request workers wrap inference in :meth:`inference_guard`. PREPARE loads
    and verifies the candidate, then waits for every active guard to leave
    (drain). COMMIT holds the barrier condition only for the atomic pointer
    swap, so new inference blocks for microseconds at most. ABORT discards
    the candidate and releases everything.
    """

    def __init__(
        self,
        name: str,
        logic_unit: ReloadableLogicUnit,
        state_holder: StageStateHolder | None = None,
        *,
        drain_timeout_s: float = 30.0,
        drain_tick: Callable[[], None] | None = None,
    ):
        self.name = name
        self.logic = logic_unit
        self.state_holder = state_holder
        self.drain_timeout_s = float(drain_timeout_s)
        # Called on the control thread while PREPARE waits for the drain.
        # Stage implementations use it to service abort frames so a long
        # reload drain cannot stall cooperative cancellation. It must not
        # re-enter handle_control_reload (the transaction lock is held).
        self.drain_tick = drain_tick
        self._cond = threading.Condition()
        self._inflight = 0
        self._tx_lock = threading.Lock()
        self._prepared_tx: Any = None
        # tx_id -> committed incarnation, bounded; makes duplicate COMMIT
        # frames (ack loss/retry) replay the recorded outcome instead of
        # failing a second swap.
        self._committed: dict[Any, int] = {}
        # Set while PREPARE is waiting for active requests to drain. Test
        # harnesses and ops tooling can wait on this instead of sleeping.
        self.drain_active = threading.Event()

    @property
    def inflight(self) -> int:
        with self._cond:
            return self._inflight

    @property
    def state_id(self) -> str | None:
        return getattr(self.state_holder, "state_id", None)

    @contextmanager
    def inference_guard(self) -> Iterator[None]:
        """Count one in-flight inference request for the drain barrier."""
        with self._cond:
            self._inflight += 1
        try:
            yield
        finally:
            with self._cond:
                self._inflight -= 1
                self._cond.notify_all()

    def _wait_for_drain(self, timeout_s: float) -> bool:
        deadline = time.monotonic() + timeout_s
        self.drain_active.set()
        try:
            while True:
                with self._cond:
                    if self._inflight == 0:
                        return True
                    remaining = deadline - time.monotonic()
                    if remaining <= 0:
                        return False
                    # Slice the wait so the control thread can pump abort
                    # frames via drain_tick; a guard exit still wakes the
                    # condition immediately and returns without a full slice.
                    self._cond.wait(min(0.05, remaining))
                if self.drain_tick is not None:
                    try:
                        self.drain_tick()
                    except Exception:  # a tick must never break the barrier
                        pass
        finally:
            self.drain_active.clear()

    def handle_control_reload(self, msg: Any) -> dict[str, Any]:
        """Process one ``control_reload`` message and return the ack map.

        Never raises for a protocol/candidate failure: every failure is a
        structured ``ok=False`` ack so the stage transport can always reply.
        """
        if not isinstance(msg, dict):
            return _ack_message(self.name, None, "prepare", False,
                                self.logic.incarnation, self.state_id,
                                "control message must be a map")
        tx_id = msg.get("tx_id")
        phase = msg.get("phase")
        try:
            with self._tx_lock:
                if phase == "prepare":
                    return self._prepare(msg, tx_id)
                if phase == "commit":
                    return self._commit(msg, tx_id)
                if phase == "abort":
                    return self._abort(tx_id)
                return _ack_message(
                    self.name, tx_id,
                    phase if isinstance(phase, str) else "unknown",
                    False, self.logic.incarnation, self.state_id,
                    f"unknown control_reload phase: {phase!r}")
        except Exception as exc:  # fail-closed: report, never escape the loop
            return _ack_message(self.name, tx_id,
                                phase if isinstance(phase, str) else "unknown",
                                False, self.logic.incarnation, self.state_id,
                                f"participant error: {exc}")

    def _prepare(self, msg: dict[str, Any], tx_id: Any) -> dict[str, Any]:
        try:
            rung = coerce_rung(msg.get("rung", ActionRung.L2_LOGIC_RELOAD))
        except ValueError as exc:
            return _ack_message(self.name, tx_id, "prepare", False,
                                self.logic.incarnation, self.state_id, str(exc))
        if rung >= ActionRung.L4_COLD_RESTART:
            return _ack_message(
                self.name, tx_id, "prepare", False,
                self.logic.incarnation, self.state_id,
                "cold_restart_required")
        if self._prepared_tx == tx_id:
            # Duplicate PREPARE for the transaction already staged: replay the
            # original PREPARE_OK vote instead of loading a second candidate.
            return _ack_message(self.name, tx_id, "prepare", True,
                                self.logic.incarnation, self.state_id)
        if self._prepared_tx is not None:
            return _ack_message(
                self.name, tx_id, "prepare", False,
                self.logic.incarnation, self.state_id,
                f"another transaction {self._prepared_tx!r} is prepared")

        module_path = msg.get("module_path")
        if not isinstance(module_path, str) or not module_path:
            return _ack_message(
                self.name, tx_id, "prepare", False,
                self.logic.incarnation, self.state_id,
                "prepare requires a non-empty module_path")
        # The wire PREPARE contract mandates SHA-256 verification; an absent or
        # wrongly typed pin must fail closed rather than skip the check.
        raw_sha = msg.get("expected_sha256")
        if not isinstance(raw_sha, str) or not raw_sha.strip():
            return _ack_message(
                self.name, tx_id, "prepare", False,
                self.logic.incarnation, self.state_id,
                "prepare requires a non-empty expected_sha256 pin")
        expected = raw_sha.strip().lower()
        target = msg.get("target_incarnation")
        target = int(target) if isinstance(target, int) and not isinstance(
            target, bool) else None

        try:
            self.logic.stage_candidate(
                module_path, expected_sha256=expected,
                target_incarnation=target)
        except CandidateRejected as exc:
            self.logic.abort_staged()
            return _ack_message(self.name, tx_id, "prepare", False,
                                self.logic.incarnation, self.state_id, str(exc))

        if not self._wait_for_drain(self.drain_timeout_s):
            self.logic.abort_staged()
            return _ack_message(
                self.name, tx_id, "prepare", False,
                self.logic.incarnation, self.state_id, "drain_timeout")

        self._prepared_tx = tx_id
        return _ack_message(self.name, tx_id, "prepare", True,
                            self.logic.incarnation, self.state_id)

    def _commit(self, msg: dict[str, Any], tx_id: Any) -> dict[str, Any]:
        # Idempotent replay of a committed transaction (duplicate COMMIT after
        # an ack loss/timeout): return the recorded outcome without swapping.
        if tx_id in self._committed:
            return _ack_message(self.name, tx_id, "commit", True,
                               self._committed[tx_id], self.state_id)
        if self._prepared_tx != tx_id:
            return _ack_message(
                self.name, tx_id, "commit", False,
                self.logic.incarnation, self.state_id,
                "commit has no matching PREPARE for this tx_id")
        target = msg.get("target_incarnation")
        target = int(target) if isinstance(target, int) and not isinstance(
            target, bool) else None
        try:
            # The condition is held only across the pointer swap; guard entry
            # blocks here for microseconds, not across module loading/drain.
            with self._cond:
                new_incarnation = self.logic.commit_staged(target)
                self._cond.notify_all()
        except Exception as exc:
            self.logic.abort_staged()
            self._prepared_tx = None
            return _ack_message(self.name, tx_id, "commit", False,
                                self.logic.incarnation, self.state_id,
                                f"commit failed: {exc}")
        self._prepared_tx = None
        self._committed[tx_id] = new_incarnation
        if len(self._committed) > 64:
            oldest = next(iter(self._committed))
            self._committed.pop(oldest, None)
        return _ack_message(self.name, tx_id, "commit", True,
                            new_incarnation, self.state_id)

    def _abort(self, tx_id: Any) -> dict[str, Any]:
        current = self._prepared_tx
        if current is not None and current != tx_id:
            # Do not destroy a different live transaction's staged candidate.
            return _ack_message(
                self.name, tx_id, "abort", False,
                self.logic.incarnation, self.state_id,
                f"abort tx {tx_id!r} does not match prepared tx {current!r}")
        # Idempotent for a repeated ABORT or an ABORT after terminal state:
        # discarding an empty staging slot and clearing the marker is safe.
        self.logic.abort_staged()
        self._prepared_tx = None
        return _ack_message(self.name, tx_id, "abort", True,
                            self.logic.incarnation, self.state_id)


# ---------------------------------------------------------------------------
# Coordinator and receipt
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ReloadReceipt:
    """Structured outcome of one coordinator-driven two-round reload."""

    tx_id: str
    status: str  # "committed" | "aborted" | "rejected"
    rung: ActionRung
    incarnation: int
    elapsed_ms: float
    weights_preserved: bool
    participants: tuple[dict[str, Any], ...] = field(default_factory=tuple)
    reason: str | None = None


class TwoRoundReloadCoordinator:
    """Drive PREPARE -> COMMIT across participants, else ABORT everywhere.

    Every participant must return ``ok=True`` from PREPARE. Any rejection,
    raised error or timeout path produces a broadcast ABORT to every
    participant. The coordinator is in-process; the ZMQ control plane drives
    the same per-participant message protocol over sockets.
    """

    def __init__(self, participants: Iterable[StageReloadParticipant]):
        self.participants: tuple[StageReloadParticipant, ...] = tuple(
            participants)
        if not self.participants:
            raise ValueError("TwoRoundReloadCoordinator requires participants")
        self._tx_seq = itertools.count(1)
        self._lock = threading.Lock()

    def _synthetic_ack(self, participant: StageReloadParticipant, tx_id: str,
                       phase: str, error: str) -> dict[str, Any]:
        return _ack_message(
            participant.name, tx_id, phase, False,
            participant.logic.incarnation, participant.state_id, error)

    def _broadcast_abort(self, tx_id: str,
                         entries: list[dict[str, Any]]) -> None:
        for participant, entry in zip(self.participants, entries):
            try:
                entry["abort"] = participant.handle_control_reload(
                    {"type": "control_reload", "tx_id": tx_id,
                     "phase": "abort"})
            except Exception as exc:  # abort itself must not raise
                entry["abort"] = self._synthetic_ack(
                    participant, tx_id, "abort", f"abort error: {exc}")

    def execute(
        self,
        *,
        module_path: str | Path,
        expected_sha256: str | None = None,
        rung: ActionRung | int = ActionRung.L2_LOGIC_RELOAD,
        target_incarnation: int | None = None,
        tx_id: str | None = None,
    ) -> ReloadReceipt:
        """Run one complete 2PC transaction and return its receipt."""
        with self._lock:
            tx_id = tx_id or f"tx-{next(self._tx_seq)}"
            started = time.perf_counter()
            rung_value = coerce_rung(rung)

            if rung_value >= ActionRung.L4_COLD_RESTART:
                return ReloadReceipt(
                    tx_id=tx_id, status="rejected", rung=ActionRung.L4_COLD_RESTART,
                    incarnation=min(p.logic.incarnation for p in self.participants),
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    weights_preserved=True, participants=(),
                    reason="cold_restart_required")

            prepare_msg = {
                "type": "control_reload", "tx_id": tx_id, "phase": "prepare",
                "module_path": str(module_path),
                "expected_sha256": expected_sha256,
                "rung": int(rung_value),
                "target_incarnation": target_incarnation,
            }
            entries: list[dict[str, Any]] = []
            all_prepared = True
            for participant in self.participants:
                try:
                    ack = participant.handle_control_reload(prepare_msg)
                except Exception as exc:
                    ack = self._synthetic_ack(
                        participant, tx_id, "prepare",
                        f"participant error: {exc}")
                entries.append({"name": participant.name, "prepare": ack})
                if not ack.get("ok"):
                    all_prepared = False

            if not all_prepared:
                self._broadcast_abort(tx_id, entries)
                return ReloadReceipt(
                    tx_id=tx_id, status="aborted", rung=rung_value,
                    incarnation=min(p.logic.incarnation for p in self.participants),
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    weights_preserved=True,
                    participants=tuple(entries),
                    reason="prepare_rejected")

            commit_msg = {
                "type": "control_reload", "tx_id": tx_id, "phase": "commit",
                "target_incarnation": target_incarnation,
            }
            all_committed = True
            for participant, entry in zip(self.participants, entries):
                try:
                    ack = participant.handle_control_reload(commit_msg)
                except Exception as exc:
                    ack = self._synthetic_ack(
                        participant, tx_id, "commit",
                        f"participant error: {exc}")
                entry["commit"] = ack
                if not ack.get("ok"):
                    all_committed = False

            if not all_committed:
                self._broadcast_abort(tx_id, entries)
                return ReloadReceipt(
                    tx_id=tx_id, status="aborted", rung=rung_value,
                    incarnation=min(p.logic.incarnation for p in self.participants),
                    elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                    weights_preserved=True,
                    participants=tuple(entries),
                    reason="commit_failed")

            incarnations = [int(entry["commit"]["incarnation"])
                            for entry in entries]
            weights_preserved = all(
                entry["commit"].get("weights_preserved") for entry in entries)
            return ReloadReceipt(
                tx_id=tx_id, status="committed", rung=rung_value,
                incarnation=max(incarnations),
                elapsed_ms=round((time.perf_counter() - started) * 1000.0, 3),
                weights_preserved=weights_preserved,
                participants=tuple(entries))
