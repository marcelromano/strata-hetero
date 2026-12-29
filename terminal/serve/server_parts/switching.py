"""serve/server_parts/switching.py - what a pool in front of the server reads to switch a model or a card in and out:
a readiness with stages, a drain lease, a request priority, and /load and /unload with a stage to report.

The endpoints the pool needs already exist (`GET /health` with `loaded`, `POST /load`, `POST /unload?wait=<s>`);
what is missing is one place that says WHERE a switch stands, so the pool never has to unload a card while a turn
still runs on it, and never sends a low-priority batch turn ahead of an interactive one.  This module holds that
state and the vocabulary; `server.py` exposes it as `GET /pool/readiness`, `POST /pool/lease` and
`POST /pool/lease/release`, and reads the priority from the `x-pool-priority: low` header the pool already sends.

Stages (`stage`): `unloaded` (no engine process), `loading` (a load started, not ready), `ready` (the engine is
up and takes requests), `serving` (a request runs now), `draining` (a lease is held: no new low-priority turn is
admitted, the running one finishes), `unloading` (an unload started, not done), `failed` (the last load or unload
failed: `detail` says why).

The lease is the pool's `POST /pool/drain` on this side: a finite lease (`ttl_s`) that the pool renews while it
works, released by the pool or expired by the clock.  It does not stop a running turn: it makes `POST /unload`
wait for it (as `?wait=` already does) and keeps low-priority turns out.
"""
from __future__ import annotations

import threading
import time
import uuid

#: The stages of a readiness answer.
STAGES = ("unloaded", "loading", "ready", "serving", "draining", "unloading", "failed")

#: The band names a request may carry (`x-pool-priority`): foreground is the default.
BANDS = ("foreground", "low")

LEASE_TTL_S = 300.0               # a lease the pool did not renew expires: a lost pool must not drain forever
LEASE_MAX_TTL_S = 3600.0           # a renewal cannot push the lease further than this from now


def band_of(headers) -> str:
    """`foreground` or `low` from a request's `x-pool-priority` header (anything else is foreground: a typo must
    never lower a request)."""
    value = str((headers or {}).get("x-pool-priority", "") or "").strip().lower()
    return "low" if value in ("low", "batch") else "foreground"


class Lease:
    """One drain lease: an id, the holder's note, when it was granted and when it expires."""
    __slots__ = ("id", "note", "band", "granted_at", "expires_at")

    def __init__(self, lease_id: str, note: str, band: str, ttl_s: float, now: float):
        self.id, self.note, self.band = lease_id, note, band
        self.granted_at, self.expires_at = now, now + ttl_s

    def view(self, now: float) -> dict:
        return {"id": self.id, "note": self.note, "band": self.band, "granted_at": round(self.granted_at, 3),
                "expires_at": round(self.expires_at, 3), "remaining_s": round(max(0.0, self.expires_at - now), 3),
                "expired": self.expires_at <= now}

    def renew(self, ttl_s: float, now: float) -> None:
        self.expires_at = min(max(self.expires_at, now + ttl_s), now + LEASE_MAX_TTL_S)


class Readiness:
    """The stage of a switch, as the pool reads it.  Thread-safe; the clock is passed in so a test can drive it.

    `stage()` is derived, not stored: the stored facts are the last load's or unload's outcome (`busy`), the live
    leases and what the server says about itself (a request running, the engine up), which `set_view` keeps.
    """

    def __init__(self, clock=time.monotonic):
        self._clock = clock
        self._lock = threading.Lock()
        self._leases: dict[str, Lease] = {}
        self._busy: str | None = None          # "loading" / "unloading" while one runs
        self._failure: str | None = None       # the last failed load/unload, why
        self._loaded = False
        self._serving = False
        self._model: str | None = None
        self._started_at = clock()
        self._loads = self._unloads = self._refusals = 0

    # ---- the server's own state ---------------------------------------------------------------
    def set_view(self, *, loaded: bool, serving: bool, model: str | None = None) -> None:
        with self._lock:
            self._loaded, self._serving = bool(loaded), bool(serving)
            if model is not None:
                self._model = model

    def begin(self, what: str) -> None:
        """A load ("loading") or an unload ("unloading") starts."""
        with self._lock:
            self._busy, self._failure = what, None

    def end(self, ok: bool, detail: str = "") -> None:
        with self._lock:
            what, self._busy = self._busy, None
            if ok:
                self._loads += what == "loading"
                self._unloads += what == "unloading"
            else:
                self._failure = detail or f"the {what} failed"

    def refuse(self) -> None:
        """A low-priority turn kept out by a lease (counted, for the pool's own metrics)."""
        with self._lock:
            self._refusals += 1

    # ---- leases -------------------------------------------------------------------------------
    def acquire(self, note: str = "", ttl_s: float = LEASE_TTL_S, band: str = "foreground") -> Lease:
        ttl_s = min(max(1.0, float(ttl_s)), LEASE_MAX_TTL_S)
        now = self._clock()
        with self._lock:
            self._drop_expired(now)
            lease = Lease(uuid.uuid4().hex[:12], str(note or ""), band, ttl_s, now)
            self._leases[lease.id] = lease
            return lease

    def renew(self, lease_id: str, ttl_s: float = LEASE_TTL_S) -> Lease | None:
        now = self._clock()
        with self._lock:
            self._drop_expired(now)
            lease = self._leases.get(lease_id)
            if lease is not None:
                lease.renew(min(max(1.0, float(ttl_s)), LEASE_MAX_TTL_S), now)
            return lease

    def release(self, lease_id: str) -> bool:
        with self._lock:
            return self._leases.pop(str(lease_id), None) is not None

    def held(self) -> bool:
        with self._lock:
            self._drop_expired(self._clock())
            return bool(self._leases)

    def remaining_s(self) -> float:
        """How long the longest live lease still runs (0.0 when none is held)."""
        with self._lock:
            now = self._clock()
            self._drop_expired(now)
            return max((v.expires_at - now for v in self._leases.values()), default=0.0)

    def _drop_expired(self, now: float) -> None:
        for k in [k for k, v in self._leases.items() if v.expires_at <= now]:
            del self._leases[k]

    # ---- the answer ---------------------------------------------------------------------------
    def stage(self) -> str:
        with self._lock:
            return self._stage_locked()

    def _stage_locked(self) -> str:
        self._drop_expired(self._clock())
        if self._busy:
            return self._busy
        if self._failure:
            return "failed"
        if self._leases:
            return "draining"
        if not self._loaded:
            return "unloaded"
        return "serving" if self._serving else "ready"

    def view(self) -> dict:
        with self._lock:
            now = self._clock()
            self._drop_expired(now)
            stage = self._stage_locked()
            return {"stage": stage, "stages": list(STAGES), "loaded": self._loaded, "serving": self._serving,
                    "model": self._model, "leases": [v.view(now) for v in self._leases.values()],
                    "draining": bool(self._leases), "detail": self._failure,
                    "counts": {"loads": self._loads, "unloads": self._unloads, "low_refused": self._refusals},
                    "uptime_s": round(now - self._started_at, 1)}


def lease_body(body) -> dict:
    """The fields of a `POST /pool/lease` body: `action` ("acquire"/"renew"/"release"), `id`, `note`, `ttl_s`,
    `band`.  Raises ValueError on a bad field, so the endpoint answers 400."""
    if body is None:
        return {"action": "acquire"}
    if not isinstance(body, dict):
        raise ValueError("the body must be a JSON object")
    action = str(body.get("action") or "acquire").lower()
    if action not in ("acquire", "renew", "release"):
        raise ValueError('action must be "acquire", "renew" or "release"')
    ttl = body.get("ttl_s", LEASE_TTL_S)
    try:
        ttl = float(ttl)
    except (TypeError, ValueError):
        raise ValueError("ttl_s must be a number") from None
    band = str(body.get("band") or "foreground").lower()
    if band not in BANDS:
        raise ValueError(f"band must be one of {', '.join(BANDS)}")
    return {"action": action, "id": str(body.get("id") or ""), "note": str(body.get("note") or "")[:160],
            "ttl_s": ttl, "band": band}
