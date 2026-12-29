"""Per-slot KV position accounting based on tokens the server has observed.

The count is an estimate in sequence cells: engines with non-token-aligned or
opaque KV layouts must provide their own capacity before a limit can be shown.
"""
from __future__ import annotations

import threading


class KVOccupancy:
    def __init__(self, slots: int):
        self.current = [0] * max(0, int(slots))
        self.peak = [0] * len(self.current)
        self._engine = [False] * len(self.current)
        self._lock = threading.Lock()

    def begin_turn(self, slot: int, prompt_cells: int = 0) -> None:
        with self._lock:
            self.current[slot] = max(0, int(prompt_cells))
            self.peak[slot] = self.current[slot]
            self._engine[slot] = False

    def observe(self, slot: int, cells: int) -> None:
        """Record a server-side token estimate unless the engine already reported real KV cells for this turn."""
        with self._lock:
            if self._engine[slot]:
                return
            self.current[slot] = max(0, int(cells))
            self.peak[slot] = max(self.peak[slot], self.current[slot])

    def begin_turn_unless_engine(self, slot: int, prompt_cells: int = 0) -> bool:
        """Apply a provisional turn baseline only if no KVSLOT sample arrived for this turn yet.

        The check and the write share the lock with set_engine(), so a concurrent KVSLOT either
        wins (and this fallback is skipped) or is applied afterwards; it can never be erased by a
        fallback that read `engine_reported` before the sample landed."""
        with self._lock:
            if self._engine[slot]:
                return False
            self.current[slot] = max(0, int(prompt_cells))
            self.peak[slot] = self.current[slot]
            self._engine[slot] = False
            return True

    def engine_reported(self, slot: int) -> bool:
        """True once the engine published an authoritative KVSLOT sample for this slot's current turn."""
        with self._lock:
            return bool(self._engine[slot])

    def set_engine(self, slot: int, cells: int, authoritative: bool = True) -> None:
        """Record the engine's authoritative physical cell count for this slot (KVSLOT).

        `authoritative=False` is a rebalance of shared physical pages caused by another slot's
        snapshot: a provisional peak that only mirrored the old owner may come down, while a
        genuinely higher earlier peak is preserved."""
        with self._lock:
            new = max(0, int(cells))
            prev_cur, prev_peak = self.current[slot], self.peak[slot]
            self.current[slot] = new
            if authoritative:
                self.peak[slot] = max(prev_peak, new)
            elif new >= prev_peak:
                self.peak[slot] = new
            elif prev_peak > prev_cur:
                self.peak[slot] = max(new, prev_peak)
            else:
                self.peak[slot] = new
            self._engine[slot] = True

    def retain(self, slot: int, cells: int) -> None:
        """Update the current resident count without ending the turn's peak."""
        self.observe(slot, cells)

    def clear(self, slot: int) -> None:
        """Forget a slot's observed occupancy, e.g. after an explicit clear or restore.

        The server-side KRV erase path () must call this together with bump_kv_gen() /
        _set_slot_held() when that feature is integrated (kept out of this PR)."""
        with self._lock:
            self.current[slot] = 0
            self.peak[slot] = 0
            self._engine[slot] = False

    def view(self, slot: int, limit_cells: int | None = None) -> dict:
        limit = limit_cells if isinstance(limit_cells, int) and not isinstance(limit_cells, bool) and limit_cells >= 0 else None
        with self._lock:
            current, peak = self.current[slot], self.peak[slot]
        return {"occupied_cells": current, "peak_cells": peak, "limit_cells": limit}
