"""serve/server_parts/slot_operations.py - the op_id ledger of the slot save / restore requests .

A slot file request that names an `op_id` is tracked here from its submission to its terminal state,
and until its owner acks it.  The retry of a request whose answer was lost finds its operation by
`op_id` (and the same payload) and reads the same terminal answer instead of saving or restoring
the slot again; the ack is what lets the next `owner_seq` go.

    POST /slots/<slot>?action=save|restore   {"filename": ..., "op_id": ..., "owner": ...,
                                             "engine_id": ..., "engine_epoch": ..., "owner_seq": N}
    GET  /slot-operations                   the capability: engine_id, engine_epoch, owner, next_seq
    GET  /slot-operations/<op_id>            one operation (404: unknown)
    POST /slot-operations/<op_id>/ack        {"owner": ..., "engine_id": ..., "engine_epoch": ..., "owner_seq": N}

The ledger is the server's, not the engine's, but the epoch is the engine run's: a restart of the engine
process (server.py Service.ensure_loaded) starts a new, empty KV, so the epoch rotates there and every
operation recorded under the previous epoch is failed closed (with a clear reason).  A request from a client
of an earlier engine run is then refused (`old_epoch`, 409) instead of reading a stale terminal answer or
acknowledging against another KV.  A server restart also gives a fresh epoch (a new ledger with it).
"""
from __future__ import annotations

import threading
import time
import uuid

#: the operations kept at once, until their owners ack them (a retrying client never needs more than
#: its own unacked ones; a stuck owner would otherwise grow the ledger for the life of the server)
CAPACITY = 256

#: how long an operation that reached its terminal state stays readable before a new submission may
#: drop the oldest unacked one (the owner had its answer or lost it; a retry still finds the newest)
TERMINAL_KEEP_S = 3600.0

#: Wire-state contract of the Strata hybrid server, published identically by /props and /slot-operations
#: for `pool_proxy.state_contract.discover` (normalize/discover/select/check_layout/check_version).
#: The engine reads STRSESS v1/v2/v3 and writes the format selected by its runtime/INFO: v3 portable when
#: STRATA_STRSESS_PORTABLE=1, otherwise v1 solo or v2 layer split.  The published contract must follow the actually
#: written format (the engine INFO line carries handoff_state_format/state_version/write_versions).  It does NOT write
#: the fork's `llama_state_seq_*` v4/v5 blobs (`upstream-v1.0.0-rotation`, `ss-<hex>`): family, kv_layout
#: and version are deliberately distinct so the pool refuses cross-engine handoff instead of sending a
#: blob the other engine would reject (after clearing its slot).  `state_layout`/
#: `state_layout_descriptor` stay empty: the server cannot observe the engine's internal fingerprints,
#: so it does not announce a layout tag it could not prove.
STATE_CONTRACT = {
    "contract": "strata-strsess-v3-portable",
    "family": "strata-hibrida",
    "kv_layout": "strata-strsess-v3-portable",
    "state_version": 3,
    "read_versions": [1, 2, 3],
    "write_versions": [3],
    "state_layout": "",
    "state_layout_descriptor": "",
    "handoff_state_format": "strata-strsess-v3-portable",
    "portable_layout": True,
    "kv_type": "",
    "layer_split": "solo",
    "state_versions_aceitos": [1, 2, 3],
}

V3_PORTABLE_FORMAT = "strata-strsess-v3-portable"
V2_FORMAT = "strata-strsess-v2"
V1_FORMAT = "strata-strsess-v1"


def _version_list(value, default: list[int]) -> list[int]:
    if isinstance(value, (list, tuple)):
        return [int(x) for x in value]
    if isinstance(value, int) and not isinstance(value, bool):
        return [value]
    if isinstance(value, str):
        out = []
        for part in value.split(","):
            part = part.strip()
            if part:
                out.append(int(part))
        if out:
            return out
    return list(default)


def build_state_contract(kv_type: str = "", layer_split: str = "solo", *, handoff_state_format: str | None = None,
                         portable_layout: bool | None = None, state_version: int | None = None,
                         write_versions=None, read_versions=None, state_versions_aceitos=None) -> dict:
    """A fresh copy of the contract, so one endpoint cannot mutate what the other publishes."""
    fmt = str(handoff_state_format or STATE_CONTRACT["handoff_state_format"])
    portable = STATE_CONTRACT["portable_layout"] if portable_layout is None else bool(portable_layout)
    if state_version is None:
        state_version = 3 if fmt == V3_PORTABLE_FORMAT else (2 if fmt == V2_FORMAT else 1)
    version = int(state_version)
    return {
        **STATE_CONTRACT,
        "contract": fmt,
        "family": STATE_CONTRACT["family"],
        "kv_layout": fmt,
        "state_version": version,
        "read_versions": _version_list(read_versions, STATE_CONTRACT["read_versions"]),
        "write_versions": _version_list(write_versions, [version]),
        "state_layout": "",
        "state_layout_descriptor": "",
        "handoff_state_format": fmt,
        "portable_layout": portable,
        "kv_type": str(kv_type or ""),
        "layer_split": str(layer_split or "solo"),
        "state_versions_aceitos": _version_list(state_versions_aceitos, STATE_CONTRACT["state_versions_aceitos"]),
    }


def state_contract_from_info(info: dict | None, kv_type: str = "", layer_split: str = "solo") -> dict:
    """Build the wire-state contract from the engine INFO facts, matching the format it actually writes."""
    info = info if isinstance(info, dict) else {}
    split = str(layer_split or "solo")
    fmt = info.get("handoff_state_format")
    if not isinstance(fmt, str) or not fmt.strip():
        fmt = V1_FORMAT if split in ("", "solo") else V2_FORMAT
    else:
        fmt = fmt.strip()
    portable = info.get("portable_layout")
    if portable is None:
        portable = fmt == V3_PORTABLE_FORMAT
    elif isinstance(portable, str):
        portable = portable.strip().lower() in ("1", "true", "yes", "on")
    else:
        portable = bool(portable)
    return build_state_contract(
        kv_type, split, handoff_state_format=fmt, portable_layout=portable,
        state_version=info.get("state_version"), write_versions=info.get("write_versions"),
        read_versions=info.get("read_versions"), state_versions_aceitos=info.get("state_versions_aceitos"))


#: why an operation recorded before an engine restart is failed closed
ENGINE_RESTART_ERROR = ("engine restarted with an empty KV; slot operations from the previous "
                        "engine_epoch are invalid")


def new_epoch() -> str:
    """A fresh engine epoch: a random UUID, one per engine run (not the server process's lifetime)."""
    return str(uuid.uuid4())


def is_uuid(value) -> bool:
    """Exactly the 8-4-4-4-12 hexadecimal form, lower or upper case (an op_id is never a path or a name)."""
    if not isinstance(value, str) or len(value) != 36:
        return False
    for i, c in enumerate(value):
        if i in (8, 13, 18, 23):
            if c != "-":
                return False
        elif c not in "0123456789abcdefABCDEF":
            return False
    return True


class SlotOperation:
    """One slot file request: its identity, its payload (what a retry must match), its status
    (queued, deferred, running, completed, failed, cancelled_before_start) and its terminal answer."""

    def __init__(self, op_id: str, owner: str, engine_id: str, engine_epoch: str, owner_seq: int,
                 action: str, slot: int, filename: str):
        self.op_id = op_id
        self.owner = owner
        self.engine_id = engine_id
        self.engine_epoch = engine_epoch
        self.owner_seq = owner_seq
        self.action = action
        self.slot = slot
        self.filename = filename
        self.status = "queued"
        self.result = None          # the HTTP answer's body, once terminal
        self.error = ""
        #  the slot KV generation captured when the operation started (None while queued).  The server
        # owns the counter; a SAVE/RESTORE whose slot generation changed before publication/ack is condemned.
        self.kv_gen = None
        self.condemned = False      # terminal failed because the slot generation changed
        self.created = time.monotonic()
        self.ended = None           # when it became terminal

    def payload(self) -> tuple:
        return self.action, self.slot, self.filename

    def terminal(self) -> bool:
        return self.status in ("completed", "failed", "cancelled_before_start")

    def to_json(self) -> dict:
        return {"op_id": self.op_id, "engine_id": self.engine_id, "owner": self.owner,
                "engine_epoch": self.engine_epoch, "owner_seq": self.owner_seq, "action": self.action,
                "status": self.status, "slot": self.slot, "filename": self.filename,
                "kv_gen": self.kv_gen,
                "result": self.result, "error": self.error}


class SlotOperationRegistry:
    """The ledger: idempotent submission by op_id, one active operation per owner, the terminal answer
    kept until the owner acks it, and the ack that advances the owner's sequence."""

    CREATED, EXACT_RETRY, CONFLICT, OVERLOADED = "created", "exact_retry", "conflict", "overloaded"
    ACCEPTED, REPEATED, OLD_EPOCH, NONTERMINAL, UNKNOWN = "accepted", "repeated", "old_epoch", "nonterminal", "unknown"

    def __init__(self, engine_id: str, owner: str = "proxy", epoch: str | None = None,
                 capacity: int = CAPACITY):
        self.engine_id = engine_id or ""
        self.owner = owner or "proxy"
        self.epoch = epoch or new_epoch()
        self.capacity = capacity
        self._lock = threading.Lock()
        self._ops: dict[str, SlotOperation] = {}
        self._acked: dict[str, int] = {}          # owner -> last acked owner_seq

    # ---- answers
    def capability(self, owner: str | None = None) -> dict:
        who = owner or self.owner
        with self._lock:
            return {"capability": "op_id-terminal-v1", "engine_id": self.engine_id,
                    "engine_epoch": self.epoch, "owner": who, "next_seq": self._acked.get(who, 0) + 1}

    def get(self, op_id: str) -> SlotOperation | None:
        with self._lock:
            return self._ops.get(op_id)

    # ---- submission
    def submit(self, op_id, owner, engine_id, engine_epoch, owner_seq, action: str, slot: int,
               filename: str) -> tuple[str, SlotOperation | None]:
        """-> (code, operation).  `created`: a new operation, run it.  `exact_retry`: the same
        operation was submitted before with the same payload: answer its state again, run nothing.
        `old_epoch`: the engine restarted since the client read the capability (or this op_id belongs to
        an earlier epoch): fail closed with 409.  `conflict`: a stale sequence, owner, engine or op_id,
        or the same op_id with another payload.  `overloaded`: the ledger is full of unacked operations."""
        if not is_uuid(op_id) or not isinstance(owner, str) or not owner or owner_seq <= 0:
            return self.CONFLICT, None
        with self._lock:
            if engine_epoch != self.epoch:
                return self.OLD_EPOCH, None
            found = self._ops.get(op_id)
            if found is not None:
                if found.engine_epoch != self.epoch:
                    return self.OLD_EPOCH, None
                same = (found.owner == owner and found.owner_seq == owner_seq and
                        found.payload() == (action, slot, filename))
                return (self.EXACT_RETRY if same else self.CONFLICT), found
            if owner != self.owner or engine_id != self.engine_id:
                return self.CONFLICT, None
            last = self._acked.get(owner, 0)
            if owner_seq <= last or owner_seq != last + 1:
                return self.CONFLICT, None
            if any(o.owner == owner and not o.terminal() for o in self._ops.values()):
                return self.CONFLICT, None       # one active operation per owner: ack the last first
            if len(self._ops) >= self.capacity and not self._drop_oldest():
                return self.OVERLOADED, None
            op = SlotOperation(op_id, owner, engine_id, engine_epoch, owner_seq, action, slot, filename)
            self._ops[op_id] = op
            return self.CREATED, op

    def _drop_oldest(self) -> bool:
        """Make room: the oldest terminal operation whose answer had TERMINAL_KEEP_S to be read
        (its owner lost it; a repeated submission with the same op_id gets `conflict`, and the
        owner's next seq is the one after its ack).  The caller holds the lock."""
        now = time.monotonic()
        cand = [o for o in self._ops.values() if o.terminal() and now - (o.ended or now) >= TERMINAL_KEEP_S]
        if not cand:
            return False
        oldest = min(cand, key=lambda o: o.owner_seq)
        del self._ops[oldest.op_id]
        return True

    # ---- epoch rotation (engine restart: new, empty KV)
    def rotate_epoch(self, reason: str = ENGINE_RESTART_ERROR) -> str:
        """Rotate `engine_epoch` after the engine process started again with an empty KV, and fail closed
        every operation recorded under the previous epoch: open ones are condemned before they can
        publish a stale answer, and completed-but-unacked ones can no longer be read as a success for
        the new KV.  A retry with the old epoch is refused (`OLD_EPOCH` -> 409) by submit(); an ack
        with the old epoch is a no-op (`OLD_EPOCH` -> 204).  -> the new epoch."""
        with self._lock:
            self.epoch = new_epoch()
            ended = time.monotonic()
            for op in self._ops.values():
                if op.engine_epoch != self.epoch:
                    op.status = "failed"
                    op.condemned = False
                    op.result = None
                    op.error = reason
                    op.ended = ended
            return self.epoch

    # ---- life
    def set_status(self, op_id: str, status: str) -> None:
        with self._lock:
            op = self._ops.get(op_id)
            if op is not None and not op.terminal():
                op.status = status

    def capture_kv_gen(self, op_id: str, kv_gen: int) -> None:
        """P1: record the slot's generation when a queued/running operation captures its state."""
        with self._lock:
            op = self._ops.get(op_id)
            if op is not None and not op.terminal():
                op.kv_gen = int(kv_gen)

    def condemn(self, op_id: str, error: str = "slot KV generation changed") -> None:
        """P1: the slot changed under an operation: terminal failed (never a publishable success); pool contract
        expects terminal status `failed` for a condemned operation."""
        with self._lock:
            op = self._ops.get(op_id)
            if op is None or op.terminal():
                return
            op.condemned = True
            op.status = "failed"
            op.result = None
            op.error = error
            op.ended = time.monotonic()

    def finish(self, op_id: str, status: str, result=None, error: str = "") -> None:
        """The terminal state, published once (a later call is ignored): the answer is stored before
        the slot is given back, so a retry reads it and never runs the operation again."""
        with self._lock:
            op = self._ops.get(op_id)
            if op is None or op.terminal():
                return
            op.status = status
            op.result = result
            op.error = error
            op.ended = time.monotonic()

    def cancel_before_start(self, op_id: str) -> None:
        with self._lock:
            op = self._ops.get(op_id)
            if op is not None and op.status in ("queued", "deferred"):
                op.status = "cancelled_before_start"
                op.error = "cancelled before it started"
                op.ended = time.monotonic()

    # ---- ack
    def ack(self, owner, op_id, engine_epoch, owner_seq) -> str:
        """-> one of ACCEPTED (the terminal operation is dropped), REPEATED (already acked: the answer
        is the same), OLD_EPOCH (the client belongs to another run of the server: nothing changes),
        NONTERMINAL (read its answer first) or UNKNOWN.  The slot's KV generation is not checked here: the
        answer was taken at publication, and a slot that serves again before the ack is the normal flow."""
        if not isinstance(owner_seq, int) or owner_seq <= 0:
            return self.UNKNOWN
        with self._lock:
            if engine_epoch != self.epoch:
                return self.OLD_EPOCH
            op = self._ops.get(op_id) if isinstance(op_id, str) else None
            if op is None:
                return self.REPEATED if owner_seq <= self._acked.get(owner, 0) else self.UNKNOWN
            if op.engine_epoch != self.epoch:
                return self.OLD_EPOCH
            if op.owner != owner or op.owner_seq != owner_seq:
                return self.UNKNOWN
            if not op.terminal():
                return self.NONTERMINAL
            self._acked[owner] = max(self._acked.get(owner, 0), owner_seq)
            del self._ops[op_id]
            return self.ACCEPTED
