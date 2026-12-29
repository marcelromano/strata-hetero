"""CPU-only tests for the per-slot KV occupancy estimate."""
from __future__ import annotations

import unittest

from serve.kv_occupancy import KVOccupancy


class FakeEngine:
    """Small protocol fake: only committed tokens consume persistent KV cells."""

    def __init__(self, limit: int | None = None):
        self.kv = KVOccupancy(2)
        self.limit = limit
        self.after_accept = None

    def turn(self, prompt: int, emitted: int, *, draft_offered: int = 0, draft_accepted: int = 0):
        self.kv.begin_turn(0, prompt)
        # Offered/rejected candidates are transient; accepted candidates are committed.
        accepted = min(max(0, draft_accepted), max(0, draft_offered))
        self.kv.observe(0, prompt + accepted)
        self.after_accept = self.kv.view(0, self.limit)
        self.kv.observe(0, prompt + emitted)
        return self.kv.view(0, self.limit)

    def retain(self, slot: int, cells: int):
        self.kv.retain(slot, cells)


class KVOccupancyTests(unittest.TestCase):
    def test_draft_and_plain_turns_count_committed_cells_consistently(self):
        engine = FakeEngine(limit=64)
        drafted = engine.turn(10, 5, draft_offered=8, draft_accepted=2)
        # Snapshot right after acceptance: only prompt (10) + accepted draft tokens (2)
        # count; offered/rejected candidates (8) are transient and must not appear.
        self.assertEqual(engine.after_accept,
                         {"occupied_cells": 12, "peak_cells": 12, "limit_cells": 64})
        self.assertNotEqual(engine.after_accept["occupied_cells"], 10 + 8)
        # After the remaining emitted tokens, occupied/peak hold prompt + emitted (15),
        # never prompt + offered draft tokens (18).
        self.assertEqual(drafted, {"occupied_cells": 15, "peak_cells": 15, "limit_cells": 64})
        plain = engine.turn(10, 5)
        self.assertEqual(drafted, plain)

    def test_unknown_limit_is_none(self):
        self.assertIsNone(FakeEngine().turn(4, 2)["limit_cells"])

    def test_peak_is_preserved_within_turn(self):
        kv = KVOccupancy(1)
        kv.begin_turn(0, 10)
        kv.observe(0, 18)
        kv.observe(0, 14)
        self.assertEqual(kv.view(0), {"occupied_cells": 14, "peak_cells": 18, "limit_cells": None})

    def test_new_turn_resets_peak(self):
        kv = KVOccupancy(1)
        kv.begin_turn(0, 10)
        kv.observe(0, 22)
        kv.begin_turn(0, 5)
        self.assertEqual(kv.view(0), {"occupied_cells": 5, "peak_cells": 5, "limit_cells": None})

    def test_retain_updates_current_without_resetting_peak(self):
        engine = FakeEngine(limit=32)
        engine.turn(8, 10, draft_offered=6, draft_accepted=2)
        engine.retain(0, 4)
        self.assertEqual(engine.kv.view(0, engine.limit),
                         {"occupied_cells": 4, "peak_cells": 18, "limit_cells": 32})

    def test_multiple_slots_are_independent(self):
        kv = KVOccupancy(2)
        kv.begin_turn(0, 3)
        kv.observe(0, 9)
        kv.begin_turn(1, 5)
        kv.observe(1, 7)
        self.assertEqual(kv.view(0), {"occupied_cells": 9, "peak_cells": 9, "limit_cells": None})
        self.assertEqual(kv.view(1), {"occupied_cells": 7, "peak_cells": 7, "limit_cells": None})

    def test_invalid_limit_is_none(self):
        kv = KVOccupancy(1)
        for limit in (-1, 1.5, "12", True, False):
            with self.subTest(limit=limit):
                self.assertIsNone(kv.view(0, limit)["limit_cells"])

    def test_engine_reported_cells_are_authoritative_for_the_turn(self):
        kv = KVOccupancy(1)
        kv.begin_turn(0, 0)
        kv.set_engine(0, 16)
        kv.observe(0, 999)                 # token-estimate fallback must not overwrite KVSLOT
        self.assertEqual(kv.view(0), {"occupied_cells": 16, "peak_cells": 16, "limit_cells": None})
        kv.begin_turn(0, 5)                # new turn: engine must report again, else fallback works
        kv.observe(0, 7)
        self.assertEqual(kv.view(0), {"occupied_cells": 7, "peak_cells": 7, "limit_cells": None})

    def test_begin_turn_unless_engine_is_atomic_against_a_prior_kvslot(self):
        kv = KVOccupancy(1)
        kv.set_engine(0, 8)                # KVSLOT arrived first: 2 pages x 4 cells
        self.assertFalse(kv.begin_turn_unless_engine(0, 5))
        self.assertEqual(kv.view(0), {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})
        # No KVSLOT yet: the fallback applies, and a later KVSLOT still replaces it.
        kv2 = KVOccupancy(1)
        self.assertTrue(kv2.begin_turn_unless_engine(0, 5))
        self.assertEqual(kv2.view(0), {"occupied_cells": 5, "peak_cells": 5, "limit_cells": None})
        kv2.set_engine(0, 8)
        self.assertEqual(kv2.view(0), {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})

    def test_clear_resets_current_and_peak_per_slot(self):
        kv = KVOccupancy(2)
        kv.begin_turn(0, 10)
        kv.observe(0, 30)
        kv.begin_turn(1, 5)
        kv.observe(1, 8)
        kv.clear(0)
        self.assertEqual(kv.view(0), {"occupied_cells": 0, "peak_cells": 0, "limit_cells": None})
        self.assertEqual(kv.view(1), {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})


if __name__ == "__main__":
    unittest.main()
