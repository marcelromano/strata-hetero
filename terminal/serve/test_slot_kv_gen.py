"""serve/test_slot_kv_gen.py -  (): per-slot KV generation (server-owned, fenced) on CPU.

    python -m unittest serve.test_slot_kv_gen -v

The server owns the authoritative per-slot `kv_gen` (monotonic; advanced by every KV mutation via
`_set_slot_held`/`bump_kv_gen`, including restore and engine restart).  `/slots`, `/slot-operations` and the
SAVE/RESTORE answers expose it; the op ledger captures it and condemns an operation whose slot changed before
ack.  Older engines that do not print the optional `kv_gen=N` token remain compatible (treated as 0).
"""
from __future__ import annotations

import json
import re
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.kv_occupancy import KVOccupancy  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.test_slots import FakeEngine, FakeProc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT.parent


class KvGen(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engine = FakeEngine()
        self.engine.slot_held = [[]]
        self.engine.kv_occupancy = KVOccupancy(1)
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.slot_save_path = self.dir.name
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def parallel_engine(self, slots=2):
        self.engine.batch = slots
        self.engine.kv_occupancy = KVOccupancy(slots)
        self.engine.info = {"slot_files": str(slots)}
        self.engine.slot_cv = threading.Condition()
        self.engine.ctl = threading.Lock()
        self.engine.slot_busy = [False] * slots
        self.engine.slot_claims, self.engine.slot_releasing = set(), set()
        self.engine._orphan_seen = {}
        self.engine.slot_held = [[] for _ in range(slots)]
        self.engine.slot_prompt = [[] for _ in range(slots)]
        self.engine.slot_used = [0.0] * slots
        self.engine.slot_live = [None] * slots

    def cap_op(self, **extra):
        cap = self.get("/slot-operations")[1]
        op = {"op_id": "11111111-2222-3333-4444-555555555555", "owner_seq": cap["next_seq"],
              "engine_epoch": cap["engine_epoch"], "engine_id": cap["engine_id"]}
        op.update(extra)
        return op

    def ack(self, op, cap):
        return self.post("/slot-operations/%s/ack" % op["op_id"],
                         {"owner": cap["owner"], "engine_id": op["engine_id"],
                          "engine_epoch": op["engine_epoch"], "owner_seq": op["owner_seq"]})[0]

    # ---- exposed fields and increments ----
    def test_slots_and_responses_expose_kv_gen_and_restore_advances_it(self):
        s, slots = self.get("/slots")
        self.assertEqual(s, 200)
        self.assertEqual(slots[0]["kv_gen"], 0)
        s, cap = self.get("/slot-operations")
        self.assertEqual(cap["kv_gen"], {"0": 0})
        s, b = self.post("/slots/0?action=save", {"filename": "a.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["kv_gen"], 0)
        s, b = self.post("/slots/0?action=restore", {"filename": "a.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["kv_gen"], 1)
        self.assertEqual(self.get("/slots")[1][0]["kv_gen"], 1)
        self.assertEqual(self.get("/slot-operations")[1]["kv_gen"], {"0": 1})

    def test_restore_advances_the_named_batch_slot_only(self):
        self.parallel_engine(2)
        self.post("/slots/1?action=save", {"filename": "b.bin"})
        s, b = self.post("/slots/1?action=restore", {"filename": "b.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.kv_gen_of(0), 0)
        self.assertEqual(self.engine.kv_gen_of(1), 1)
        self.assertEqual(b["kv_gen"], 1)

    def test_layer_split_slot_files_and_refusals(self):
        self.parallel_engine(3)
        self.engine.info.update(prefill_stages=2, context=262144)
        self.engine._set_slot_held(0, [70])
        self.engine._set_slot_held(2, [81, 82])
        initial = [self.engine.kv_gen_of(i) for i in range(3)]
        path = Path(self.dir.name, "staged.bin")
        s, b = self.post("/slots/2?action=save", {"filename": path.name})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["kv_gen"], initial[2])
        self.assertEqual(self.engine.proc.sent, [f"SAVE 2 {path}\n"])

        for why in ("payload checksum mismatch", "payload ends early", "saved with another layer split"):
            with self.subTest(why=why):
                self.engine.script = [f"SERR invalid 0 session file: {why}\n"]
                s, b = self.post("/slots/2?action=restore", {"filename": path.name})
                self.assertEqual((s, b["error"]["kind"]), (400, "invalid"))
                self.assertIn(why, b["error"]["message"])
                self.assertEqual(self.engine.slot_held, [[70], [], [81, 82]])
                self.assertEqual([self.engine.kv_gen_of(i) for i in range(3)], initial)
                self.assertFalse(self.engine.ended)
        s, _ = self.post("/slots/2?action=restore", {"filename": "missing.bin"})
        self.assertEqual(s, 404)
        self.assertEqual(self.engine.proc.sent[1:], [f"RESTORE 2 {path}\n"] * 3)

        self.engine.script = ["SESSION 1234 1234\n", "SWAIT validate 60\n", "SWAIT transfer 60\n",
                              "RESTORED 17 1234 1.0 kv_gen=2\n"]
        s, b = self.post("/slots/2?action=restore", {"filename": path.name})
        self.assertEqual(s, 200, b)
        self.assertEqual((b["id_slot"], b["n_restored"], b["kv_gen"]), (2, 17, initial[2] + 1))
        self.assertEqual(self.engine.proc.sent[-1], f"RESTORE 2 {path}\n")
        self.assertEqual(self.engine.slot_held[0], [70])
        self.assertEqual([self.engine.kv_gen_of(i) for i in range(2)], initial[:2])

    def test_every_mirror_mutation_point_bumps_through_the_single_writer(self):
        self.parallel_engine(2)
        for slot in range(2):
            before = [self.engine.kv_gen_of(0), self.engine.kv_gen_of(1)]
            self.engine._set_slot_held(slot, [1, 2, 3])
            self.assertEqual(self.engine.kv_gen_of(slot), before[slot] + 1)
            self.assertEqual(self.engine.kv_gen_of(1 - slot), before[1 - slot])
        # an engine restart advances, never resets, the generation (old captured generations stay fenced)
        self.assertEqual(self.engine.kv_gen_of(0), 1)
        saved = self.engine.slot_kv_gen
        self.engine.slot_kv_gen = [g + 1 for g in saved]
        self.assertEqual(self.engine.kv_gen_of(0), 2)

    def test_source_has_no_mirror_mutation_outside_the_bumping_writer(self):
        """If a slot_held assignment is added directly instead of _set_slot_held, the generation does not bump:
        the test fails.  Same for the engine mutation points the plan lists (cached_tick/reset/restore)."""
        src = (ROOT / "serve/server.py").read_text(encoding="utf-8")
        direct = re.findall(r"self\.slot_held\[[^\]]+\]\s*=", src)
        self.assertEqual(len(direct), 1, f"direct slot_held writes besides the helper: {direct}")
        # the helper assigns and bumps
        self.assertRegex(src, r"def _set_slot_held[\s\S]{0,600}bump_kv_gen")
        self.assertGreaterEqual(src.count("self._set_slot_held("), 7)
        cpp = (REPO / "engine/src/program/generate.cpp").read_text(encoding="utf-8")
        lines = cpp.splitlines()
        ticks = 0
        for i, line in enumerate(lines):
            if "cached_tick = ++slot_cache_clock;" in line:
                ticks += 1
                nxt = lines[i + 1] if i + 1 < len(lines) else ""
                self.assertRegex(nxt, r"\+\+(sl\.kv_gen|sl->kv_gen);", f"cached_tick without kv_gen at line {i + 1}")
        self.assertGreaterEqual(ticks, 12)
        self.assertNotRegex(cpp, r"\bsl = BSlot\{\};")
        self.assertNotRegex(cpp, r"bs\[\(size_t\)[^\n]*\] = BSlot\{\};")
        self.assertIn("reset_bslot", cpp)
        self.assertRegex(cpp, r'printf\("SAVED[^\n]*kv_gen=')
        self.assertRegex(cpp, r'printf\("RESTORED[^\n]*kv_gen=')
        self.assertIn("++sl->kv_gen;", cpp)

    # ---- fencing: capture vs ack and capture vs publication ----
    def test_slot_reused_between_save_and_ack_keeps_the_saved_answer(self):
        # normal flow: the pool saves, the slot serves another conversation, then the ack arrives
        op = self.cap_op()
        s, b = self.post("/slots/0?action=save", {"filename": "g.bin", **op})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["kv_gen"], 0)
        self.engine._set_slot_held(0, [9])
        self.assertEqual(self.ack(op, self.get("/slot-operations")[1]), 204)

    def test_mutation_during_save_condemns_before_publication(self):
        op = self.cap_op()
        original = self.engine.session_file

        def mutating_save(action, path, slot=None):
            r = original(action, path, slot=slot)
            self.engine._set_slot_held(0, [42])       # the slot changed while the save was captured
            return r

        self.engine.session_file = mutating_save
        s, b = self.post("/slots/0?action=save", {"filename": "m.bin", **op})
        self.assertEqual(s, 409, b)
        self.assertEqual(b["error"]["kind"], "generation_changed")
        got = self.get("/slot-operations/" + op["op_id"])
        self.assertEqual(got[0], 200)
        self.assertEqual(got[1]["status"], "failed")
        self.assertIn("generation", got[1]["error"])
        s, again = self.post("/slots/0?action=save", {"filename": "m.bin", **op})
        self.assertEqual(s, 409, again)

    def test_old_engine_without_kv_gen_token_is_compatible(self):
        op = self.cap_op()
        self.engine.script = ["SAVED 10 20 3.0\n"]   # old 4-field line: no kv_gen token
        s, b = self.post("/slots/0?action=save", {"filename": "old.bin", **op})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["kv_gen"], 0)
        self.assertNotIn("engine_kv_gen", b)
        self.engine.script = ["SAVED 10 20 3.0 kv_gen=7\n"]
        self.engine.proc = FakeProc(self.engine)
        cap = self.get("/slot-operations")[1]
        op2 = dict(op, op_id="33333333-3333-3333-3333-333333333333", owner_seq=cap["next_seq"])
        s, b = self.post("/slots/0?action=save", {"filename": "old2.bin", **op2})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["engine_kv_gen"], 7)
        self.assertEqual(b["kv_gen"], 0, "the server remains the single owner of the ledger generation")


if __name__ == "__main__":
    unittest.main()
