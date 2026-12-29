"""serve/test_slot_save_async.py -  : async slot saves (SAVEASYNC/SAVESTARTED/SAVEPROG/SAVEWAIT/SAVEDONE)
with a fake engine and a real pump thread (no GPU, no pack).

    python -m unittest serve.test_slot_save_async -v
"""
from __future__ import annotations

import json
import queue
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
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeOut:
    """A proc.stdout iterable fed by the fake engine; sentinel None ends the pump."""
    def __init__(self):
        self.q = queue.Queue()
        self.closed = False

    def put(self, line):
        if not self.closed:
            self.q.put(line)

    def end(self):
        if not self.closed:
            self.closed = True
            self.q.put(None)

    def __iter__(self):
        return self

    def __next__(self):
        line = self.q.get()
        if line is None:
            raise StopIteration
        return line

    def close(self):
        self.end()


class AsyncProc:
    """Fake engine process speaking the  async-save protocol."""
    def __init__(self, engine):
        self.engine = engine
        self.stdin = self
        self.stdout = FakeOut()
        self.sent: list[str] = []
        self.killed = False
        self.pending: dict[str, dict] = {}
        self.start_error: str | None = None   # e.g. "memory 0 not enough RAM"
        self.start_silent = False
        self.cancel_silent = False
        self.auto_saved = False               # finish SAVEASYNC immediately
        self.restore_tokens = 62993           # RESTORED <tokens> reported by this fake engine
        self.restore_kvslot = False           # emit KVSLOT for the restored slot
        self.restore_kvslot_first = True      # KVSLOT before RESTORED (pump first) or after (callback first)
        self.lock = threading.Lock()

    def put(self, line: str):
        self.stdout.put(line)

    def write(self, s: str):
        self.sent.append(s)
        for line in s.splitlines():
            self.dispatch(line)

    def dispatch(self, line: str):
        f = line.split()
        if not f:
            return
        cmd = f[0]
        if cmd == "SAVEASYNC":
            tag = f[1]
            if self.engine.batch:
                slot = int(f[2])
                path = line.split(None, 3)[3] if len(f) > 3 else ""
            else:
                slot = 0
                path = line.split(None, 2)[2] if len(f) > 2 else ""
            with self.lock:
                self.pending[tag] = {"slot": slot, "path": path}
            if self.start_error is not None:
                self.put(f"SAVEDONE {tag} SERR {self.start_error}\n")
                return
            if self.start_silent:
                return
            kv = self.engine.kv_gen_of(slot)
            self.put(f"SAVESTARTED {tag} 123 456 7.5 kv_gen={kv}\n")
            if self.auto_saved:
                self.finish_save(tag)
        elif cmd == "SAVECANCEL":
            tag = f[1]
            if self.cancel_silent:
                return
            with self.lock:
                self.pending.pop(tag, None)
            self.put(f"SAVEDONE {tag} SERR cancelled 0 cancelled by request\n")
        elif cmd == "SAVE":
            rest = line[len("SAVE "):]
            if self.engine.batch and rest[:1].isdigit():
                _, _, path = rest.partition(" ")
            else:
                path = rest
            with self.lock:
                Path(path).write_bytes(b"x" * 1234)
            self.put("SAVED 62993 1234 401.5 kv_gen=1\n")
        elif cmd == "RESTORE":
            rest = line[len("RESTORE "):]
            slot = 0
            if self.engine.batch and rest[:1].isdigit():
                slot_txt, _, path = rest.partition(" ")
                slot = int(slot_txt)
            else:
                path = rest
            if not Path(path).exists():
                self.put("SERR invalid 0 no such file\n")
            else:
                restored = f"RESTORED {self.restore_tokens} 1234 560.2 kv_gen=0\n"
                kvslot = f"KVSLOT {slot} 2 2 2 8 4\n" if self.restore_kvslot else None
                if kvslot is not None and self.restore_kvslot_first:
                    self.put(kvslot)
                    self.put(restored)
                else:
                    self.put(restored)
                    if kvslot is not None:
                        threading.Timer(0.2, lambda line=kvslot: self.put(line)).start()
        elif cmd in ("BGEN", "BGENI"):
            slot = int(f[1])
            tok = 257
            self.put(f"BT {slot} {tok}\n")
            self.put(f"BDONE {slot} 1 stop 1.0\n")
        elif cmd == "GEN":
            self.put("T 257\n")
            self.put("DONE 1 1 1.0 1.0 stop 0 0 0\n")
        elif cmd == "DIE":
            self.stdout.end()

    def finish_save(self, tag: str, *, tokens=123, written=456, ms=20.0, kv_gen=None, saved=True,
                    error="io", published=0, reason="disk error"):
        with self.lock:
            rec = self.pending.pop(tag, None)
        kv = (rec["slot"] if rec else 0)
        if kv_gen is None:
            kv_gen = self.engine.kv_gen_of(kv)
        if saved:
            self.put(f"SAVEDONE {tag} SAVED {tokens} {written} {ms:.1f} kv_gen={kv_gen}\n")
        else:
            self.put(f"SAVEDONE {tag} SERR {error} {published} {reason}\n")

    def progress(self, tag: str, done: int, total: int):
        self.put(f"SAVEPROG {tag} {done} {total}\n")

    def wait_line(self, tag: str, seconds: float):
        self.put(f"SAVEWAIT {tag} flush {seconds:g}\n")

    def flush(self):
        pass

    def poll(self):
        return -9 if self.killed else None

    def kill(self):
        self.killed = True
        self.stdout.end()

    def wait(self, timeout=None):
        return -9

    def close(self):
        self.stdout.end()


class AsyncEngine(StrataEngine):
    def __init__(self):
        super().__init__("strata", ["--max-context", "65536"], lazy=True)
        self.max_context = 65536
        self.unloaded, self.ended = False, False
        self.lines = queue.Queue()
        self.batch = 2
        self.kv_occupancy = KVOccupancy(self.batch)
        self.info = {"slot_files": "2", "save_async": 1}
        self.slot_cv = threading.Condition()
        self.ctl = threading.Lock()
        self.wlock = threading.Lock()
        self.slot_q = [queue.Queue(), queue.Queue()]
        self.slot_busy = [False, False]
        self.slot_claims, self.slot_releasing = set(), set()
        self._orphan_seen = {}
        self.slot_held = [[], []]
        self.slot_prompt = [[], []]
        self.slot_used = [0.0, 0.0]
        self.slot_live = [None, None]
        self.silence_s = 300.0
        self.proc = None
        self.pump = None


class AsyncSlots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.tok = ByteTokenizer()
        cls.engine = AsyncEngine()
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.slot_save_path = cls.dir.name
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.dir.cleanup()

    def setUp(self):
        self.engine.silence_s = 300.0
        self.svc.slot_save_path = self.dir.name
        self.svc.save_wait_s = 0.2
        old = self.engine.proc
        if old is not None:
            old.stdout.end()
            if self.engine.pump is not None:
                self.engine.pump.join(timeout=2)
        self.engine._fail_async_saves("test reset")
        self.engine.ended = False
        self.engine.unloaded = False
        self.engine.batch = 2
        self.engine.kv_occupancy = KVOccupancy(self.engine.batch)
        self.engine.kv_capacity = {}
        self.engine.kv_main_capacity = None
        self.engine.info = {"slot_files": "2", "save_async": 1}
        self.engine.slot_q = [queue.Queue(), queue.Queue()]
        self.engine.slot_busy = [False, False]
        self.engine.slot_claims, self.engine.slot_releasing = set(), set()
        self.engine.slot_held = [[], []]
        self.engine.slot_prompt = [[], []]
        self.engine.slot_used = [0.0, 0.0]
        self.engine.slot_live = [None, None]
        self.engine.ctl = threading.Lock()
        self.engine.slot_cv = threading.Condition()
        self.engine._ctl_held = False
        self.engine.gen = getattr(self.engine, "gen", 0) + 1
        while not self.engine.lines.empty():
            self.engine.lines.get_nowait()
        self.proc = AsyncProc(self.engine)
        self.engine.proc = self.proc
        self.engine.pump = threading.Thread(target=self.engine._pump, daemon=True)
        self.engine.pump.start()
        lease = getattr(self.svc, "_save_lease", None)
        if lease is not None and lease.held():
            lease.release()
        from serve.server_parts.slot_operations import SlotOperationRegistry
        self.svc.slot_ops = SlotOperationRegistry("test-engine-" + str(time.time_ns()))

    def tearDown(self):
        self.proc.stdout.end()
        if self.engine.pump is not None:
            self.engine.pump.join(timeout=2)
        self.engine._fail_async_saves("test tearDown")
        lease = getattr(self.svc, "_save_lease", None)
        if lease is not None and lease.held():
            lease.release()

    def post(self, path, body, headers=None, timeout=30):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers=headers or {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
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

    def cap(self):
        return self.get("/slot-operations")[1]

    def op(self, seq, op_id, filename="a.bin"):
        cap = self.cap()
        return {"filename": filename, "op_id": op_id, "owner_seq": seq,
                "engine_epoch": cap["engine_epoch"], "engine_id": cap["engine_id"]}

    def wait_op(self, op_id, statuses, timeout=5.0):
        end = time.monotonic() + timeout
        op = None
        while time.monotonic() < end:
            s, b = self.get(f"/slot-operations/{op_id}")
            if s == 200:
                op = b
                if b.get("status") in statuses:
                    return b
            time.sleep(0.02)
        self.fail(f"operation {op_id} did not reach {statuses}: {op}")

    def tag_of(self, n=0):
        lines = [l for l in self.proc.sent if l.startswith("SAVEASYNC ")]
        return lines[n].split()[1]

    def test_restore_kvslot_and_callback_integration_order_is_deterministic(self):
        """  integration: both pump-before-callback and callback-before-pump give 8/8/8."""
        for first in (True, False):
            with self.subTest(kvslot_first=first):
                # fresh pump/engine state between the two orderings
                if self.engine.proc is not None:
                    old = self.engine.proc
                    old.stdout.end()
                    if self.engine.pump is not None:
                        self.engine.pump.join(timeout=2)
                while not self.engine.lines.empty():
                    self.engine.lines.get_nowait()
                self.engine.kv_occupancy = KVOccupancy(2)
                self.engine.kv_capacity = {}
                self.engine.kv_main_capacity = None
                self.engine.batch = 2
                self.engine.ended = False
                self.engine.unloaded = False
                self.engine.slot_q = [queue.Queue(), queue.Queue()]
                self.engine.slot_busy = [False, False]
                self.engine.slot_claims, self.engine.slot_releasing = set(), set()
                self.engine._orphan_seen = {}
                self.engine.slot_held = [[], []]
                self.engine.slot_prompt = [[], []]
                self.engine.slot_used = [0.0, 0.0]
                self.engine.slot_live = [None, None]
                self.proc = AsyncProc(self.engine)
                self.proc.restore_tokens = 5
                self.proc.restore_kvslot = True
                self.proc.restore_kvslot_first = first
                self.engine.proc = self.proc
                self.engine.pump = threading.Thread(target=self.engine._pump, daemon=True)
                self.engine.pump.start()
                self.engine.kv_occupancy.begin_turn(1, 40)
                self.engine.kv_occupancy.observe(1, 90)
                Path(self.dir.name, f"occ-{first}.bin").write_bytes(b"x")
                s, b = self.post(f"/slots/1?action=restore", {"filename": f"occ-{first}.bin"})
                self.assertEqual((s, b.get("n_restored")), (200, 5), b)
                if not first:
                    time.sleep(0.35)   # let the delayed KVSLOT reach the pump
                self.assertEqual(self.engine.kv_occupancy.view(1),
                                 {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})
                self.assertEqual(self.engine.kv_capacity[1]["seq_exclusive_cells"], 8)
                self.assertEqual(self.engine.kv_capacity[1]["seq_cells"], 8)

    def test_restore_resets_kv_peak_to_the_restored_state(self):
        kv = self.engine.kv_occupancy
        Path(self.dir.name, "empty.bin").write_bytes(b"x")
        Path(self.dir.name, "three.bin").write_bytes(b"x")
        kv.begin_turn(0, 40)
        kv.observe(0, 90)
        self.proc.restore_tokens = 0
        s, b = self.post("/slots/0?action=restore", {"filename": "empty.bin"})
        self.assertEqual((s, b.get("n_restored")), (200, 0), b)
        self.assertEqual(kv.view(0), {"occupied_cells": 0, "peak_cells": 0, "limit_cells": None})
        kv.begin_turn(1, 30)
        kv.observe(1, 70)
        self.proc.restore_tokens = 3
        s, b = self.post("/slots/1?action=restore", {"filename": "three.bin"})
        self.assertEqual((s, b.get("n_restored")), (200, 3), b)
        self.assertEqual(kv.view(1), {"occupied_cells": 3, "peak_cells": 3, "limit_cells": None})

    def test_async_save_returns_202_running_and_retry_is_idempotent(self):
        cap = self.cap()
        op_id = "11111111-1111-1111-1111-111111111111"
        req = self.op(cap["next_seq"], op_id, "a.bin")
        s, b = self.post("/slots/1?action=save", req)
        self.assertEqual(s, 202, b)
        self.assertEqual(b["op"]["op_id"], op_id)
        self.assertEqual(b["op"]["status"], "running")
        tag = self.tag_of()
        self.assertTrue(self.proc.sent[0].startswith(f"SAVEASYNC {tag} 1 "))
        s2, b2 = self.post("/slots/1?action=save", req)
        self.assertEqual(s2, 202, b2)
        self.assertEqual([l for l in self.proc.sent if l.startswith("SAVEASYNC")], [self.proc.sent[0]])
        self.proc.progress(tag, 16 << 20, 1198691396)
        self.proc.wait_line(tag, 5)
        time.sleep(0.05)
        self.assertEqual(self.get(f"/slot-operations/{op_id}")[1]["status"], "running")
        self.proc.finish_save(tag, tokens=63000, written=1198691396, ms=2000.0)
        op = self.wait_op(op_id, ("completed",))
        self.assertEqual((op["status"], op["owner_seq"]), ("completed", cap["next_seq"]))
        s3, b3 = self.post("/slots/1?action=save", req)
        self.assertEqual(s3, 200, b3)
        self.assertEqual(b3["op"]["status"], "completed")
        self.assertEqual((b3["id_slot"], b3["filename"], b3["n_saved"], b3["n_written"]),
                         (1, "a.bin", 63000, 1198691396))
        self.assertAlmostEqual(b3["timings"]["save_ms"], 2000.0)
        self.assertEqual(len([l for l in self.proc.sent if l.startswith("SAVEASYNC")]), 1)

    def test_async_save_supported_requires_info_flag(self):
        self.engine.info = {"slot_files": "2"}
        self.assertFalse(self.engine.save_async_supported())
        cap = self.cap()
        op_id = "22222222-2222-2222-2222-222222222222"
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.post(
            "/slots/1?action=save", self.op(cap["next_seq"], op_id, "sync.bin"))))
        t.start(); t.join(10)
        self.assertEqual(out["r"][0], 200, out["r"])
        self.assertTrue(any(l.startswith("SAVE 1 ") for l in self.proc.sent))
        self.assertFalse(any(l.startswith("SAVEASYNC") for l in self.proc.sent))

    def test_pending_save_does_not_block_another_slot(self):
        cap = self.cap()
        op_id = "33333333-3333-3333-3333-333333333333"
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op_id, "pending.bin"))
        self.assertEqual(s, 202, b)
        tag = self.tag_of()
        self.engine.slot_busy[0] = True
        self.proc.put("BT 0 42\n")
        self.proc.put("BDONE 0 1 stop 1.0\n")
        self.assertEqual(self.engine.slot_q[0].get(timeout=2).strip(), "BT 0 42")
        self.assertTrue(self.engine.slot_q[0].get(timeout=2).startswith("BDONE 0 1 "))
        self.engine.slot_busy[0] = False
        Path(self.dir.name, "other.bin").write_bytes(b"x")
        s2, b2 = self.post("/slots/0?action=restore", {"filename": "other.bin"})
        self.assertEqual(s2, 200, b2)
        self.assertEqual(self.get(f"/slot-operations/{op_id}")[1]["status"], "running")
        self.proc.finish_save(tag)
        self.wait_op(op_id, ("completed",))

    def test_second_save_waits_for_the_lease_then_is_refused_with_memory(self):
        cap = self.cap()
        op1 = "44444444-4444-4444-4444-444444444444"
        op2 = "55555555-5555-5555-5555-555555555555"
        self.svc.save_wait_s = 0.1
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op1, "one.bin"))
        self.assertEqual(s, 202, b)
        # the service save lease is still held while the async write runs
        lease = getattr(self.svc, "_save_lease")
        self.assertTrue(lease.held() and lease.holder() == op1)
        self.assertFalse(lease.acquire(0.05, holder=op2))
        # a second tracked op with the same owner is refused by the one-active-op ledger
        cap2 = self.cap()
        s2, b2 = self.post("/slots/0?action=save", self.op(cap2["next_seq"], op2, "two.bin"))
        self.assertEqual(s2, 409, b2)
        self.assertEqual(len([l for l in self.proc.sent if l.startswith("SAVEASYNC")]), 1)
        self.proc.finish_save(self.tag_of())
        self.wait_op(op1, ("completed",))
        self.assertFalse(lease.held())

    def test_early_refusal_before_savestarted_returns_error_and_frees_lease(self):
        self.proc.start_error = "memory 0 not enough RAM for the snapshot"
        cap = self.cap()
        op_id = "66666666-6666-6666-6666-666666666666"
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op_id, "oom.bin"))
        self.assertEqual(s, 503, b)
        self.assertEqual(b["error"]["kind"], "memory")
        op = self.wait_op(op_id, ("failed",))
        self.assertIn("not enough RAM", op["error"])
        self.proc.start_error = None
        op2 = "77777777-7777-7777-7777-777777777777"
        s2, b2 = self.post("/slots/1?action=save", self.op(cap["next_seq"], op2, "ok.bin"))
        self.assertEqual(s2, 202, b2)

    def test_late_failure_marks_operation_failed_and_releases_lease(self):
        cap = self.cap()
        op_id = "88888888-8888-8888-8888-888888888888"
        req = self.op(cap["next_seq"], op_id, "fail.bin")
        s, b = self.post("/slots/1?action=save", req)
        self.assertEqual(s, 202, b)
        tag = self.tag_of()
        self.proc.finish_save(tag, saved=False, error="io", published=1, reason="folder flush failed")
        op = self.wait_op(op_id, ("failed",))
        self.assertIn("folder flush failed", op["error"])
        s2, b2 = self.post("/slots/1?action=save", req)
        self.assertEqual(s2, 200, b2)
        self.assertEqual(b2["op"]["status"], "failed")
        self.assertIn("folder flush failed", b2["error"]["message"])
        self.assertEqual(len([l for l in self.proc.sent if l.startswith("SAVEASYNC")]), 1)
        op2 = "99999999-9999-9999-9999-999999999999"
        s3, b3 = self.post("/slots/1?action=save", self.op(cap["next_seq"], op2, "next.bin"))
        self.assertEqual(s3, 202, b3)

    def test_generation_changed_during_save_is_condemned(self):
        cap = self.cap()
        op_id = "aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        req = self.op(cap["next_seq"], op_id, "gen.bin")
        s, b = self.post("/slots/1?action=save", req)
        self.assertEqual(s, 202, b)
        tag = self.tag_of()
        self.engine.bump_kv_gen(1, "test mutation")
        self.assertIn(f"SAVECANCEL {tag}\n", self.proc.sent)
        self.proc.finish_save(tag, saved=True, kv_gen=0)
        op = self.wait_op(op_id, ("failed",))
        self.assertIn("generation", op["error"])
        s2, b2 = self.post("/slots/1?action=save", req)
        self.assertEqual(s2, 409, b2)

    def test_restore_cancels_a_pending_save_on_the_same_slot(self):
        cap = self.cap()
        op_id = "bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op_id, "c.bin"))
        self.assertEqual(s, 202, b)
        tag = self.tag_of()
        Path(self.dir.name, "r.bin").write_bytes(b"x")
        s2, b2 = self.post("/slots/1?action=restore", {"filename": "r.bin"})
        self.assertEqual(s2, 200, b2)
        self.assertIn(f"SAVECANCEL {tag}\n", self.proc.sent)
        op = self.wait_op(op_id, ("failed",))
        self.assertNotEqual(op["status"], "completed")

    def test_engine_death_on_pending_save_fails_operation_and_releases_lease(self):
        cap = self.cap()
        op_id = "cccccccc-cccc-cccc-cccc-cccccccccccc"
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op_id, "close.bin"))
        self.assertEqual(s, 202, b)
        self.proc.stdout.end()
        self.engine.pump.join(timeout=3)
        op = self.wait_op(op_id, ("failed",))
        self.assertIn("ended", op["error"])
        lease = getattr(self.svc, "_save_lease", None)
        self.assertTrue(lease is None or not lease.held())
        self.assertEqual(self.engine._async_saves, {})

    def test_watchdog_fails_a_silent_pending_save(self):
        self.engine.silence_s = 0.25
        cap = self.cap()
        op_id = "dddddddd-dddd-dddd-dddd-dddddddddddd"
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op_id, "silent.bin"))
        self.assertEqual(s, 202, b)
        op = self.wait_op(op_id, ("failed",), timeout=3)
        self.assertIn("said nothing", op["error"])
        lease = getattr(self.svc, "_save_lease", None)
        self.assertTrue(lease is None or not lease.held())

    def test_savestarted_timeout_before_writer_fails_cleanly(self):
        self.proc.start_silent = True
        self.engine.silence_s = 0.2
        cap = self.cap()
        op_id = "eeeeeeee-eeee-eeee-eeee-eeeeeeeeeeee"
        s, b = self.post("/slots/1?action=save", self.op(cap["next_seq"], op_id, "nostart.bin"))
        self.assertEqual(s, 500, b)
        self.assertIn("SAVESTARTED", b["error"]["message"])
        self.wait_op(op_id, ("failed",))
        lease = getattr(self.svc, "_save_lease", None)
        self.assertTrue(lease is None or not lease.held())


if __name__ == "__main__":
    unittest.main()
