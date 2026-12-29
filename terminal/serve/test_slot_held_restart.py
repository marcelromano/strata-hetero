"""serve/test_slot_held_restart.py -  ( ): slot_held / /slots held_tokens after engine.restart().

CPU only: a RestartingEngine stands in for `strata --serve` (the same fake as test_engine_epoch, whose
restart() deliberately does NOT clear slot_held/slot_prompt, reproducing the caveat recorded in
earlier engine-epoch result).  On restart the new engine has a fresh, empty KV, so
Service.ensure_loaded() must clear the mirrors alongside slot_ops.rotate_epoch() while keeping
slot_kv_gen monotonic: /slots and /metrics must not advertise cached tokens that no longer exist in RAM.

    python -m unittest serve.test_slot_held_restart -v
"""
from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.kv_occupancy import KVOccupancy  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402
from serve.test_engine_epoch import RestartingEngine  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class HeldRestart(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engine = RestartingEngine()
        self.configure_batch(2)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.slot_save_path = self.dir.name
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def configure_batch(self, slots: int):
        e = self.engine
        e.batch = slots
        e.kv_occupancy = KVOccupancy(slots)
        e.info = {"slot_files": str(slots)}
        e.slot_cv = threading.Condition()
        e.ctl = threading.Lock()
        e.slot_busy = [False] * slots
        e.slot_claims, e.slot_releasing = set(), set()
        e._orphan_seen = {}
        e.slot_held = [[] for _ in range(slots)]
        e.slot_prompt = [[] for _ in range(slots)]
        e.slot_used = [0.0] * slots
        e.slot_live = [None] * slots
        e.slot_kv_gen = [0] * slots

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=30) as r:
            return r.status, json.loads(r.read())

    def fill_held(self):
        self.engine._set_slot_held(0, list(range(120)))
        self.engine._set_slot_held(1, list(range(60)))
        self.engine.slot_prompt = [list(range(120)), list(range(60))]

    def restart_engine(self):
        self.engine.ended = True
        with self.svc.fifo:
            self.svc.ensure_loaded()
        self.assertEqual(self.engine.restarts, 1)

    def test_slots_held_tokens_are_zeroed_on_restart_with_monotonic_kv_gen(self):
        self.fill_held()
        cap1 = self.get("/slot-operations")[1]
        _, before = self.get("/slots")
        self.assertEqual([s["n_prompt_tokens"] for s in before], [120, 60])
        self.assertEqual([s["n_cached_tokens"] for s in before], [120, 60])
        self.assertEqual([s["kv_gen"] for s in before], [1, 1])

        self.restart_engine()

        self.assertEqual(self.engine.slot_held, [[], []])
        self.assertEqual(self.engine.slot_prompt, [[], []])
        _, after = self.get("/slots")
        self.assertEqual([s["n_prompt_tokens"] for s in after], [0, 0])
        self.assertEqual([s["n_cached_tokens"] for s in after], [0, 0])
        self.assertEqual([s["kv_gen"] for s in after], [2, 2], "restart advanced kv_gen, never reset it")
        cap2 = self.get("/slot-operations")[1]
        self.assertNotEqual(cap2["engine_epoch"], cap1["engine_epoch"])
        self.assertEqual(cap2["kv_gen"], {"0": 2, "1": 2})
        self.assertEqual(cap2["state_contract"], cap1["state_contract"])
        # /metrics publishes the same slots_view, also with held_tokens zeroed
        _, metrics = self.get("/metrics")
        self.assertEqual([s["held_tokens"] for s in metrics["live"]["slots"]], [0, 0])

    def test_no_restart_keeps_held_tokens_and_epoch(self):
        self.fill_held()
        cap1 = self.get("/slot-operations")[1]
        with self.svc.fifo:
            self.svc.ensure_loaded()
        self.assertEqual(self.engine.restarts, 0)
        self.assertEqual(self.get("/slot-operations")[1]["engine_epoch"], cap1["engine_epoch"])
        _, slots = self.get("/slots")
        self.assertEqual([s["n_cached_tokens"] for s in slots], [120, 60])
        self.assertEqual([s["kv_gen"] for s in slots], [1, 1])

    def test_ensure_loaded_tolerates_an_engine_without_slot_mirrors(self):
        """Lifecycle-style fakes (ResidentEngine) have no slot_held/slot_prompt: rotation still runs."""
        class MinimalEngine:
            unloaded = False
            starts = 0

            def alive(self):
                return False

            def restart(self):
                self.starts += 1

            def kv_gen_of(self, slot):
                return 0

        eng = MinimalEngine()
        svc = Service(eng, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        svc.slot_save_path = self.dir.name
        cap1 = svc.slot_operations_view()[1]
        with svc.fifo:
            svc.ensure_loaded()
        self.assertEqual(eng.starts, 1)
        self.assertNotEqual(svc.slot_operations_view()[1]["engine_epoch"], cap1["engine_epoch"])

    def test_real_strata_engine_restart_resets_mirrors_and_bumps_kv_gen(self):
        """Production proof: StrataEngine.restart() re-runs __init__, which zeroes slot_held/slot_prompt
        and increments slot_kv_gen.  CPU only: popen is replaced by a fake process that says READY."""
        from unittest import mock

        class ReadyProcess:
            def __init__(self):
                self.stdin = __import__("io").StringIO()
                self.stdout = __import__("io").StringIO("INFO batch_slots=2\nREADY 65536\n")
                self.returncode = None

            def poll(self):
                return None

            def wait(self, timeout=None):
                return 0

            def terminate(self):
                pass

            def kill(self):
                pass

        class InitRestartEngine(StrataEngine):
            def close(self):
                pass

        eng = InitRestartEngine("strata-fake", ["--max-context", "65536"], lazy=True)
        eng.batch = 2
        eng.slot_held = [[1, 2, 3], [4, 5]]
        eng.slot_prompt = [[1, 2, 3], [4, 5]]
        eng.slot_kv_gen = [7, 9]
        with mock.patch.dict("os.environ", {"STRATA_KEEP_LEFTOVERS": "1"}), \
                mock.patch("serve.server.popen", side_effect=lambda *a, **kw: ReadyProcess()):
            eng.restart(tries=1)
        self.assertEqual(eng.slot_held, [[], []])
        self.assertEqual(eng.slot_prompt, [[], []])
        self.assertEqual(eng.slot_kv_gen, [8, 10], "kv_gen is monotonic across restarts")
        self.assertEqual([s["held_tokens"] for s in eng.slots_view()], [0, 0])


if __name__ == "__main__":
    unittest.main()
