"""Arbitration of concurrent SAVE operations ().

The engine's RAM preflight is not a reservation: two SAVEs that each fit on
their own can be admitted together and then exhaust RAM together.  This module
is the lease that serialises them: one SAVE holds it, a second waits for a
bounded time and is then refused with a typed `memory` error instead of being
admitted.

It is deliberately small and knows nothing about the server or the engine:

    lease = SaveLease()
    try:
        run_exclusive(lease, timeout_s, lambda: engine.session_file(action, path))
    except SaveBusy:
        ...                           # refused: another save held the lease

`timeout_s` 0 or less: no waiting (a second SAVE is refused at once).  The
lease is not re-entrant and does not retry by itself; the caller decides what a
refusal means.  The integration point for  (op_id/ack, slot operations)
is `acquire`/`release`: an operation lease per resource (the engine's control
line, a slot's session) is the same shape, and the op_id path can hold it
across its asynchronous ack instead of inside one request.
"""
from __future__ import annotations

import threading


class SaveBusy(Exception):
    """Another save holds the lease for this engine."""

    def __init__(self, waited_s: float = 0.0, holder: str | None = None):
        self.waited_s = waited_s
        self.holder = holder
        text = "another save is in progress"
        if holder:
            text += f" ({holder})"
        if waited_s:
            text += f"; waited {waited_s:g} s"
        super().__init__(text)


class SaveLease:
    """One lease per engine.  `acquire` waits at most `timeout_s` and returns False when it could not."""

    def __init__(self):
        self._lock = threading.Lock()
        self._holder: str | None = None
        self._free = threading.Event()
        self._free.set()

    def acquire(self, timeout_s: float = 0.0, holder: str | None = None) -> bool:
        wait = max(0.0, float(timeout_s or 0.0))
        if not self._free.wait(timeout=wait):
            return False
        with self._lock:
            if not self._free.is_set():    # another waiter woke first
                return False
            self._free.clear()
            self._holder = holder
            return True

    def release(self) -> None:
        with self._lock:
            if self._free.is_set():
                raise RuntimeError("release without acquire")
            self._holder = None
            self._free.set()

    def held(self) -> bool:
        return not self._free.is_set()

    def holder(self) -> str | None:
        return self._holder


def run_exclusive(lease: SaveLease, timeout_s: float, call, holder: str | None = "save"):
    """`call()` under the lease and its result; SaveBusy when the lease is busy for longer than
    `timeout_s`.  An exception from `call` propagates, the lease released."""
    if not lease.acquire(timeout_s, holder=holder):
        raise SaveBusy(waited_s=max(0.0, float(timeout_s or 0.0)), holder=lease.holder())
    try:
        return call()
    finally:
        lease.release()


def save_lease_of(service) -> SaveLease:
    """The service's one save lease, made on first use (so a Service built by an older test still works)."""
    lease = getattr(service, "_save_lease", None)
    if lease is None:
        lease = SaveLease()
        service._save_lease = lease
    return lease
