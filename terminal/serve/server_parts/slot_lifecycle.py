"""Small, engine-agnostic lifecycle primitives for individual server slots.

This module deliberately does not change the HTTP server or the existing global
pool readiness API. Callers can use :class:`SlotLifecycle` to track one slot's
readiness, finite ownership lease, and compatible state restoration.
"""
from __future__ import annotations

import math
import threading
import time
import uuid
from dataclasses import dataclass, field as dataclass_field
from typing import Callable


STAGES = ("unloaded", "loading", "ready", "busy", "draining", "error")
ALLOWED_TRANSITIONS = {
    "unloaded": {"loading"},
    "loading": {"unloaded", "ready", "error"},
    "ready": {"unloaded", "loading", "busy", "draining", "error"},
    "busy": {"ready", "draining", "error"},
    "draining": {"unloaded", "loading", "ready", "error"},
    "error": {"unloaded", "loading"},
}


class SlotLifecycleError(ValueError):
    """Base class for invalid slot lifecycle operations."""


class LeaseConflict(SlotLifecycleError):
    """Raised when a live lease already owns the slot."""


class IncompatibleState(SlotLifecycleError):
    """Raised when saved state does not match a slot's runtime shape."""


@dataclass(frozen=True)
class SlotConfig:
    model: str
    ctx: int
    kv_dtype: str


@dataclass(frozen=True)
class SlotLease:
    id: str
    slot_id: str
    owner: str
    expires_at: float


@dataclass
class _Slot:
    config: SlotConfig
    stage: str = "unloaded"
    value: object = None
    detail: str = ""
    lease: SlotLease | None = None
    restore_lock: threading.Lock = dataclass_field(default_factory=threading.Lock, repr=False)
    restoring: bool = False


class SlotLifecycle:
    """Thread-safe state for slots with an injectable monotonic clock.

    ``restore`` validates model/context/KV dtype and invokes the supplied
    callback with the requested slot id. Slot metadata and value are published
    only after that callback succeeds, so a raised exception leaves the prior
    slot state intact (the callback should stage its work before committing).
    """

    def __init__(self, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self._lock = threading.RLock()
        self._slots: dict[str, _Slot] = {}

    def add(self, slot_id: str, config: SlotConfig, *, stage: str = "unloaded", value=None) -> None:
        self._check_stage(stage)
        if not slot_id:
            raise SlotLifecycleError("slot id must be non-empty")
        with self._lock:
            if slot_id in self._slots:
                raise SlotLifecycleError(f"slot already exists: {slot_id}")
            self._slots[slot_id] = _Slot(config=config, stage=stage, value=value)

    def view(self, slot_id: str) -> dict:
        with self._lock:
            slot = self._get(slot_id)
            self._expire(slot)
            masked = slot.lease is not None and slot.stage != "busy"
            return {
                "slot_id": slot_id,
                "stage": "draining" if masked else slot.stage,
                "config": slot.config,
                "value": slot.value,
                "detail": "" if masked else slot.detail,
                "lease": slot.lease,
            }

    def transition(self, slot_id: str, stage: str, *, detail: str = "") -> None:
        self._check_stage(stage)
        with self._lock:
            slot = self._get(slot_id)
            if slot.restoring:
                raise SlotLifecycleError(f"slot {slot_id} is restoring")
            if stage not in ALLOWED_TRANSITIONS[slot.stage]:
                raise SlotLifecycleError(f"invalid slot transition: {slot.stage} -> {stage}")
            slot.stage = stage
            slot.detail = detail if stage == "error" else ""

    def acquire(self, slot_id: str, owner: str, ttl_s: float) -> SlotLease:
        ttl_s = float(ttl_s)
        if not owner or not math.isfinite(ttl_s) or ttl_s <= 0:
            raise SlotLifecycleError("lease owner and finite positive ttl_s are required")
        with self._lock:
            slot = self._get(slot_id)
            self._expire(slot)
            if slot.lease is not None:
                raise LeaseConflict(f"slot {slot_id} has a live lease")
            if slot.stage not in ("ready", "busy"):
                raise SlotLifecycleError(f"slot {slot_id} cannot be leased while {slot.stage}")
            lease = SlotLease(uuid.uuid4().hex, slot_id, owner, self._clock() + ttl_s)
            slot.lease = lease
            return lease

    def release(self, slot_id: str, lease_id: str, owner: str) -> bool:
        with self._lock:
            slot = self._get(slot_id)
            self._expire(slot)
            lease = slot.lease
            if lease is None or lease.id != lease_id or lease.owner != owner:
                return False
            slot.lease = None
            return True

    def restore(self, slot_id: str, config: SlotConfig, value,
                apply_restore: Callable[[str, SlotConfig, object], object]) -> object:
        """Restore only ``slot_id``; incompatibility or callback failure changes no slot data."""
        with self._lock:
            slot = self._get(slot_id)
            restore_lock = slot.restore_lock
        with restore_lock:
            with self._lock:
                slot = self._get(slot_id)
                self._expire(slot)
                if slot.lease is not None:
                    raise LeaseConflict(f"slot {slot_id} has a live lease")
                expected = slot.config
                if config != expected:
                    mismatches = [name for name in ("model", "ctx", "kv_dtype")
                                  if getattr(config, name) != getattr(expected, name)]
                    raise IncompatibleState("incompatible slot state: " + ", ".join(mismatches))
                previous_stage, previous_detail = slot.stage, slot.detail
                slot.restoring = True
                slot.stage, slot.detail = "loading", ""
            try:
                restored = apply_restore(slot_id, config, value)
            except BaseException:
                with self._lock:
                    slot.stage, slot.detail = previous_stage, previous_detail
                    slot.restoring = False
                raise
            with self._lock:
                slot.value = restored
                slot.stage, slot.detail = "ready", ""
                slot.restoring = False
            return restored

    def _get(self, slot_id: str) -> _Slot:
        try:
            return self._slots[slot_id]
        except KeyError:
            raise SlotLifecycleError(f"unknown slot: {slot_id}") from None

    @staticmethod
    def _check_stage(stage: str) -> None:
        if stage not in STAGES:
            raise SlotLifecycleError(f"unknown slot stage: {stage}")

    def _expire(self, slot: _Slot) -> None:
        if slot.lease is not None and slot.lease.expires_at <= self._clock():
            slot.lease = None
