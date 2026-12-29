"""serve/test_slots.py - llama-server compatible /slots/0?action=save|restore over the engine's SAVE/RESTORE lines
(mock engine: no GPU, no pack).

    python -m unittest serve.test_slots -v
"""
from __future__ import annotations

import json
import os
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
from serve.server import (ByteTokenizer, Service, StrataEngine, serve, slot_filename_problem,  # noqa: E402
                          slot_save_dir)

ROOT = Path(__file__).resolve().parents[1]


class FakeProc:
    """Stands in for the engine process: answers SAVE / RESTORE lines like `strata --serve` does."""

    def __init__(self, engine):
        self.engine = engine
        self.stdin = self
        self.sent: list[str] = []

    def write(self, s):
        self.sent.append(s)
        head, _, rest = s.strip().partition(" ")
        cmd, path = head, rest
        if cmd in ("SAVE", "RESTORE") and path[:1].isdigit():   # a batch engine: SAVE <slot> <path>
            _, _, path = path.partition(" ")
        script = self.engine.script
        if script is not None:                      # a scripted answer: a list of lines, None = the process ends
            # played by its own thread, like the real engine's output: write() returns at once, so the server's
            # wait (and its deadline) is already running when a delayed line arrives
            def play():
                for line in script:
                    if self.killed:
                        return
                    if isinstance(line, float):
                        time.sleep(line)
                    else:
                        self.engine.lines.put(line)
            self.player = threading.Thread(target=play, daemon=True)
            self.player.start()
            return
        if cmd == "SAVE":
            if self.engine.fail:
                self.engine.lines.put("SERR invalid 0 no complete session to save\n")
            else:
                Path(path).write_bytes(b"x" * 1234)
                self.engine.lines.put("SAVED 62993 1234 401.5\n")
        elif cmd == "RESTORE":
            if not Path(path).exists() or self.engine.fail:
                self.engine.lines.put("SERR invalid 0 session file: saved with another model (model fingerprint differs)\n")
            else:
                self.engine.lines.put("RESTORED 62993 1234 560.2\n")
        elif cmd == "DIE":
            self.engine.lines.put(None)

    def flush(self):
        pass

    def poll(self):
        return -9 if self.killed else None

    killed = False

    def kill(self):
        self.killed = True

    def wait(self, timeout=None):
        return -9


class FakeEngine(StrataEngine):
    def __init__(self):
        super().__init__("strata", ["--max-context", "65536"], lazy=True)
        self.max_context = 65536
        self.unloaded, self.ended = False, False
        self.lines = queue.Queue()
        self.fail = False
        self.script = None
        self.proc = FakeProc(self)


class Slots(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        tok = ByteTokenizer()
        cls.engine = FakeEngine()
        cls.svc = Service(cls.engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.slot_save_path = cls.dir.name
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.dir.cleanup()

    def setUp(self):
        self.engine.fail = False
        self.engine.script = None
        self.engine.silence_s = 300.0
        self.fresh_engine()
        self.svc.slot_save_path = self.dir.name

    def fresh_engine(self):
        self.engine.ended = False
        old = getattr(self.engine.proc, "player", None)
        if old is not None:                          # the previous scripted engine has finished...
            self.engine.proc.killed = True
            old.join(timeout=5)
        while not self.engine.lines.empty():         # ...and left no line for the next exchange
            self.engine.lines.get_nowait()
        self.engine.proc = FakeProc(self.engine)

    def post(self, path, body, headers=None):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers=headers or {"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_hy4_flash_refuses_session_files_without_touching_the_engine(self):
        self.svc.model_arch = "hy4-flash"
        self.addCleanup(setattr, self.svc, "model_arch", None)
        for action in ("save", "restore"):
            status, _ = self.post(f"/slots/0?action={action}", {"filename": "x.bin"})
            self.assertEqual(status, 501)
        self.assertEqual(self.engine.proc.sent, [])
        self.assertFalse(self.engine.ended)

    def test_a_foreign_page_or_a_form_never_reaches_the_engine(self):
        for action in ("save", "restore"):
            for headers, code in (({"Content-Type": "application/json", "Origin": "http://evil.example.com"}, 403),
                                  ({"Content-Type": "text/plain"}, 415),
                                  ({"Content-Type": "application/x-www-form-urlencoded"}, 415)):
                s, b = self.post(f"/slots/0?action={action}", {"filename": "x.bin"}, headers)
                self.assertEqual(s, code, (action, headers, b))
        self.assertEqual(self.engine.proc.sent, [])
        self.assertFalse(Path(self.dir.name, "x.bin").exists())

    def test_save_writes_into_the_slot_save_path(self):
        s, b = self.post("/slots/0?action=save", {"filename": "a.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual(self.engine.proc.sent, [f"SAVE {Path(self.dir.name, 'a.bin')}\n"])
        self.assertEqual((b["id_slot"], b["filename"], b["n_saved"], b["n_written"]), (0, "a.bin", 62993, 1234))
        self.assertAlmostEqual(b["timings"]["save_ms"], 401.5)

    def test_restore_answers_like_llama_server(self):
        self.post("/slots/0?action=save", {"filename": "b.bin"})
        s, b = self.post("/slots/0?action=restore", {"filename": "b.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual((b["id_slot"], b["filename"], b["n_restored"], b["n_read"]), (0, "b.bin", 62993, 1234))
        self.assertAlmostEqual(b["timings"]["restore_ms"], 560.2)

    def test_restore_updates_solo_slot_occupancy(self):
        """ (): a solo restore publishes the confirmed RESTORED token count as the slot's
        occupied and peak cells, not the zero from an untouched status."""
        from serve.kv_occupancy import KVOccupancy
        had_occ = hasattr(self.engine, "kv_occupancy")
        self.engine.kv_occupancy = KVOccupancy(1)
        self.engine.kv_occupancy.begin_turn(0, 12)
        self.engine.kv_occupancy.observe(0, 999)

        def cleanup():
            with self.svc.status_lock:
                self.svc.status.pop("prompt_tokens", None)
            if not had_occ:
                self.engine.__dict__.pop("kv_occupancy", None)
        self.addCleanup(cleanup)
        self.post("/slots/0?action=save", {"filename": "solo-occ.bin"})
        s, b = self.post("/slots/0?action=restore", {"filename": "solo-occ.bin"})
        self.assertEqual((s, b.get("n_restored")), (200, 62993), b)
        slot = self.get("/slots")[1][0]
        self.assertEqual(slot["kv_occupancy"],
                         {"occupied_cells": 62993, "peak_cells": 62993, "limit_cells": None})
        self.assertEqual(slot["n_prompt_tokens"], 62993)
        self.assertEqual(self.engine.kv_occupancy.view(0),
                         {"occupied_cells": 62993, "peak_cells": 62993, "limit_cells": None})

    def test_refused_file_is_an_error_not_a_success(self):
        self.post("/slots/0?action=save", {"filename": "c.bin"})
        self.engine.fail = True
        s, b = self.post("/slots/0?action=restore", {"filename": "c.bin"})
        self.assertEqual(s, 400, b)
        self.assertIn("fingerprint", b["error"]["message"])

    def test_missing_file_is_not_found(self):
        s, b = self.post("/slots/0?action=restore", {"filename": "never-saved.bin"})
        self.assertEqual(s, 404, b)
        self.assertEqual(self.engine.proc.sent, [])

    def test_filename_cannot_leave_the_directory(self):
        for bad in ("../x.bin", "/etc/passwd", "a/b.bin", "", ".", "..", "x\ny.bin",
                    # Windows: another drive, a stream, devices with and without an extension, names Windows trims
                    "D:escape.bin", "C:\\x.bin", "a.bin:stream", "NUL", "nul.txt", "CON.bin", "com1.x", "LPT9",
                    "a.bin.", "a.bin ", ".hidden", ".a.bin.0123456789abcdef.tmp", "x\x7fy", "a*b", "a?b", 'a"b',
                    "a<b", "a>b", "a|b", "x" * 201, None, 5, ["a"]):
            s, b = self.post("/slots/0?action=save", {"filename": bad})
            self.assertEqual(s, 400, (bad, b))
        self.assertEqual(self.engine.proc.sent, [])

    def test_ordinary_names_are_accepted(self):
        for good in ("a.bin", "chat-2026-10-03.bin", "a.bin.tmp", "consul.bin", "nullable", "caf\u00e9.bin",
                     "\u4f1a\u8bdd.bin", "x" * 200):
            self.assertIsNone(slot_filename_problem(good), good)

    def test_relative_save_dir_becomes_absolute(self):
        with tempfile.TemporaryDirectory() as base:
            got = slot_save_dir("sessions", base)
            self.assertEqual(got, os.path.join(base, "sessions"))
            self.assertTrue(os.path.isabs(got) and os.path.isdir(got))
            if os.name != "nt":
                self.assertEqual(os.stat(got).st_mode & 0o777, 0o700)
            self.assertEqual(slot_save_dir(got, "/elsewhere"), got)     # an absolute path stays as it is
            cwd = os.getcwd()
            try:
                os.chdir(base)
                self.assertEqual(os.path.realpath(slot_save_dir("rel")), os.path.realpath(os.path.join(base, "rel")))
            finally:
                os.chdir(cwd)
            for bad in ("", "  ", None, 3, "a\nb"):
                with self.assertRaises(ValueError):
                    slot_save_dir(bad, base)

    def test_engine_gets_an_absolute_path_on_one_line(self):
        self.post("/slots/0?action=save", {"filename": "abs.bin"})
        line = self.engine.proc.sent[0]
        self.assertTrue(line.endswith("\n") and line.count("\n") == 1)
        self.assertTrue(os.path.isabs(line[len("SAVE "):-1]))

    def test_restore_of_a_link_reaches_the_engine_which_decides(self):
        """The server only checks the name exists (lstat); the engine opens it without following a link."""
        if os.name == "nt":
            self.skipTest("symlinks need privileges on Windows")
        target = Path(self.dir.name, "real.bin")
        target.write_bytes(b"x")
        link = Path(self.dir.name, "link.bin")
        link.symlink_to(target)
        dangling = Path(self.dir.name, "dangling.bin")
        dangling.symlink_to(Path(self.dir.name, "nothing"))
        self.engine.script = ["SERR invalid 0 session file: x: a symbolic link, not a file\n"]
        for name in ("link.bin", "dangling.bin"):
            s, b = self.post("/slots/0?action=restore", {"filename": name})
            self.assertEqual(s, 400, b)
            self.assertIn("symbolic link", b["error"]["message"])

    def test_progress_lines_keep_a_long_save_alive(self):
        self.engine.silence_s = 0.3
        self.engine.script = [0.2, "SESSION 268435456 1198691396\n", 0.2, "SESSION 536870912 1198691396\n", 0.2,
                              "SAVED 63000 1198691396 2000.0\n"]
        t0 = time.monotonic()
        s, b = self.post("/slots/0?action=save", {"filename": "long.bin"})
        self.assertEqual(s, 200, b)
        self.assertGreater(time.monotonic() - t0, 0.5)       # the lines arrived during the wait, past its 0.3 s
        self.assertEqual(b["n_written"], 1198691396)
        self.assertFalse(self.engine.ended)

    def test_a_small_save_reports_its_only_partial_block(self):
        """B: a file below one 16 MiB block still reports (the start, then its last partial block)."""
        self.engine.silence_s = 0.3
        self.engine.script = ["SESSION 0 56834\n", 0.2, "SESSION 56834 56834\n", 0.2, "SAVED 120 56834 410.0\n"]
        s, b = self.post("/slots/0?action=save", {"filename": "small.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["n_written"], 56834)
        self.assertFalse(self.engine.ended)

    def test_a_blocking_step_gets_its_announced_allowance(self):
        """B: SWAIT gives one non-streaming step (a flush, the device transfer) its own bounded wait."""
        self.engine.silence_s = 0.3
        self.engine.script = ["SESSION 1198691396 1198691396\n", "SWAIT flush 1\n", 0.7, "SWAIT publish 1\n", 0.7,
                              "SAVED 63000 1198691396 2000.0\n"]
        t0 = time.monotonic()
        s, b = self.post("/slots/0?action=save", {"filename": "flush.bin"})
        self.assertEqual(s, 200, b)
        self.assertGreater(time.monotonic() - t0, 1.3)       # longer than the silence limit, twice
        self.assertFalse(self.engine.ended)
        Path(self.dir.name, "flush.bin").write_bytes(b"x")    # the scripted engine wrote nothing; restore needs a file
        self.engine.script = ["SESSION 16777216 1198691396\n", 0.2, "SWAIT validate 1\n", 0.7, "SWAIT transfer 1\n", 0.7,
                              "RESTORED 63000 1198691396 900.0\n"]
        s, b = self.post("/slots/0?action=restore", {"filename": "flush.bin"})
        self.assertEqual(s, 200, b)

    def test_a_blocking_step_that_never_ends_is_ended(self):
        """B: the allowance is a bound, not a heartbeat: a step that outlives it ends the engine."""
        self.engine.silence_s = 0.3
        self.engine.script = ["SWAIT flush 1\n"]               # then nothing
        t0 = time.monotonic()
        s, b = self.post("/slots/0?action=save", {"filename": "stuck.bin"})
        took = time.monotonic() - t0
        self.assertEqual(s, 500, b)
        self.assertGreater(took, 0.9)
        self.assertLess(took, 5)
        self.assertIn("blocking step allowed 1 s", b["error"]["message"])
        self.assertTrue(self.engine.ended and self.engine.proc.killed)

    def test_progress_ends_the_allowance(self):
        """B: after a SESSION line the ordinary silence limit applies again (the allowance was for one step)."""
        self.engine.silence_s = 0.3
        self.engine.script = ["SWAIT transfer 2\n", "SESSION 1 2\n", 0.8, "SAVED 1 2 1.0\n"]
        s, b = self.post("/slots/0?action=save", {"filename": "reset.bin"})
        self.assertEqual(s, 500, b)
        self.assertIn("said nothing", b["error"]["message"])
        self.assertNotIn("blocking step", b["error"]["message"])
        self.assertTrue(self.engine.ended)

    def test_malformed_allowances_end_the_engine(self):
        for script in (["SWAIT flush 0\n"], ["SWAIT flush 3601\n"], ["SWAIT 5\n"], ["SWAIT flush x\n"],
                       ["SWAIT flush -1\n"], ["SWAIT fl:sh 5\n"], ["SWAIT flush 5 extra\n"]):
            with self.subTest(script=script):
                self.fresh_engine()
                self.engine.script = script + [0.1, "SAVED 1 2 1.0\n"]
                s, b = self.post("/slots/0?action=save", {"filename": "bad.bin"})
                self.assertEqual(s, 500, b)
                self.assertTrue(self.engine.ended and self.engine.proc.killed)

    def test_a_silent_engine_is_ended_not_waited_for(self):
        self.engine.silence_s = 0.3
        self.engine.script = []                      # the engine never answers
        t0 = time.monotonic()
        s, b = self.post("/slots/0?action=save", {"filename": "silent.bin"})
        self.assertEqual(s, 500, b)
        self.assertLess(time.monotonic() - t0, 5)
        self.assertIn("said nothing", b["error"]["message"])
        self.assertTrue(self.engine.ended and self.engine.proc.killed)
        self.assertTrue(self.svc.fifo.acquire(blocking=False))   # the FIFO was released
        self.svc.fifo.release()
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertFalse(self.svc.status["busy"])

    def test_engine_death_is_a_server_error(self):
        self.engine.script = [None]
        s, b = self.post("/slots/0?action=save", {"filename": "dead.bin"})
        self.assertEqual(s, 500, b)

    def test_failed_restore_transfer_is_a_server_error(self):
        Path(self.dir.name, "t.bin").write_bytes(b"x")
        self.engine.script = ["SESSION 268435456 1198691396\n",
                              "FATAL restoring the session file failed after the device state was changed: copy\n"]
        s, b = self.post("/slots/0?action=restore", {"filename": "t.bin"})
        self.assertEqual(s, 500, b)
        self.assertIn("device state", b["error"]["message"])

    def test_malformed_or_mismatched_reply_is_a_server_error(self):
        for script in (["RESTORED 1 2 3\n"], ["SAVED x y z\n"], ["SAVED 1 2\n"], ["T 5\n"]):
            self.engine.script = script
            self.engine.ended = False
            self.engine.proc = FakeProc(self.engine)
            s, b = self.post("/slots/0?action=save", {"filename": "m.bin"})
            self.assertEqual(s, 500, (script, b))
            self.assertTrue(self.engine.ended, script)           # out of step: the engine is ended

    def test_out_of_protocol_lines_end_the_engine(self):
        """R4: a line this exchange does not allow is not a heartbeat, and an answer must hold valid numbers."""
        for script in (["SESSION nonsense\n"], ["SESSION 5\n"], ["SESSION -1 10\n"], ["SESSION 11 10\n"],
                       ["SESSION 8 10\n", "SESSION 4 10\n"],      # progress going back
                       ["SAVED -1 -2 nan\n"], ["SAVED 1 2 nan\n"], ["SAVED 1 2 inf\n"], ["SAVED 1 2 -5\n"],
                       ["SAVED +1 2 3\n"], ["ERR bare refusal\n"], ["SERR weird 0 x\n"], ["SERR io 2 x\n"],
                       ["SERR io\n"], ["garbage\n"]):
            self.engine.script = script
            self.engine.ended = False
            self.engine.proc = FakeProc(self.engine)
            s, b = self.post("/slots/0?action=save", {"filename": "p.bin"})
            self.assertEqual(s, 500, (script, b))
            self.assertTrue(self.engine.ended and self.engine.proc.killed, script)
            json.dumps(b, allow_nan=False)                        # standard JSON

    def test_log_lines_are_not_answers(self):
        self.engine.script = ["INFO something\n", "SAVED 1 2 3.0\n"]
        s, b = self.post("/slots/0?action=save", {"filename": "i.bin"})
        self.assertEqual(s, 200, b)
        self.assertFalse(self.engine.ended)

    def test_typed_refusals_have_their_own_codes(self):
        """R5: the engine's category decides the status, never the words of the message."""
        cases = [("storage", "No space left on device", 507), ("storage", "espace insuffisant", 507),
                 ("memory", "out of memory for the write buffer", 503), ("invalid", "not enough disk space", 400),
                 ("invalid", "saved with another model", 400), ("io", "Permission denied", 500),
                 ("io", "RAM", 500)]
        for kind, msg, code in cases:
            self.engine.script = [f"SERR {kind} 0 {msg}\n"]
            s, b = self.post("/slots/0?action=save", {"filename": "k.bin"})
            self.assertEqual(s, code, (kind, msg, b))
            self.assertEqual(b["error"]["kind"], kind)
            self.assertEqual(b["error"]["message"], msg)
            self.assertNotIn("published", b["error"])
            self.assertFalse(self.engine.ended)                   # a refusal keeps the engine

    def test_published_failure_is_reported(self):
        """R3: the folder flush failed after the rename - the new file replaced the old one; the answer says so."""
        self.engine.script = ["SERR io 1 flushing the directory: Input/output error (the new file has already "
                              "replaced the old one)\n"]
        s, b = self.post("/slots/0?action=save", {"filename": "pub.bin"})
        self.assertEqual(s, 500, b)
        self.assertTrue(b["error"]["published"])
        self.assertIn("replaced", b["error"]["message"])

    def test_disk_and_ram_refusals_have_their_own_codes(self):
        self.engine.script = ["SERR storage 0 session file: not enough disk space (1143 MiB plus a reserve of 4096 "
                              "MiB needed, 10 MiB free)\n"]
        self.assertEqual(self.post("/slots/0?action=save", {"filename": "d.bin"})[0], 507)
        Path(self.dir.name, "r.bin").write_bytes(b"x")
        self.engine.script = ["SERR memory 0 session file: not enough RAM to read it (1143 MiB plus a floor of 2560 "
                              "MiB needed, 900 MiB available)\n"]
        self.assertEqual(self.post("/slots/0?action=restore", {"filename": "r.bin"})[0], 503)

    def test_slot_work_counts_as_activity_and_shows_in_status(self):
        seen = {}

        def during():
            time.sleep(0.15)
            with self.svc.status_lock:
                seen.update(self.svc.status)
        self.engine.script = [0.4, "SAVED 1 2 3.0\n"]
        self.svc.last_request_at = 0
        t = threading.Thread(target=during)
        t.start()
        s, _ = self.post("/slots/0?action=save", {"filename": "act.bin"})
        t.join()
        self.assertEqual(s, 200)
        self.assertTrue(seen.get("busy"))
        self.assertEqual(seen.get("phase"), "saving the session")
        self.assertGreater(self.svc.last_request_at, time.time() - 5)
        self.assertFalse(self.svc.status["busy"])
        self.assertEqual(self.svc.status["queued"], 0)
        self.assertEqual(self.svc.unload(idle_for=60), "busy")        # just active: the idle unload waits

    def test_only_slot_zero_and_known_actions(self):
        self.assertEqual(self.post("/slots/1?action=save", {"filename": "d.bin"})[0], 400)   # no batch slot 1
        self.assertEqual(self.post("/slots/0?action=erase_all", {"filename": "d.bin"})[0], 400)
        self.assertEqual(self.post("/slots/x?action=save", {"filename": "d.bin"})[0], 400)
        self.assertEqual(self.engine.proc.sent, [])

    def test_disabled_without_a_slot_save_path(self):
        saved = self.svc.slot_save_path
        self.svc.slot_save_path = None
        try:
            s, b = self.post("/slots/0?action=save", {"filename": "e.bin"})
        finally:
            self.svc.slot_save_path = saved
        self.assertEqual(s, 501, b)

    def test_parallel_requests_serve_the_named_slot(self):
        """: with batch slots any slot is served, one at a time, and the slot goes on the command line."""
        self.engine.batch = 2
        self.engine.info = {"slot_files": "2"}
        try:
            self.engine.slot_cv = threading.Condition()
            self.engine.ctl = threading.Lock()
            self.engine.slot_busy = [False, False]
            self.engine.slot_claims, self.engine.slot_releasing = set(), set()
            self.engine._orphan_seen = {}
            s, b = self.post("/slots/1?action=save", {"filename": "p.bin"})
        finally:
            self.engine.batch = 0
            self.engine.info = {}
        self.assertEqual(s, 200, b)
        self.assertEqual(b["id_slot"], 1)
        self.assertEqual(self.engine.proc.sent, [f"SAVE 1 {Path(self.dir.name, 'p.bin')}\n"])

    def test_a_parallel_request_on_a_slot_the_engine_cannot_file_is_refused(self):
        """per-slot files need the engine's INFO slot_files; an engine without them serves slot 0 only."""
        self.engine.batch = 2
        self.engine.info = {}
        try:
            s, b = self.post("/slots/1?action=save", {"filename": "p.bin"})
        finally:
            self.engine.batch = 0
        self.assertEqual(s, 501, b)
        self.assertEqual(b["error"]["kind"], "unsupported")
        self.assertEqual(self.engine.proc.sent, [])

    def test_save_and_restore_every_batch_slot(self):
        """P0 slot-ops: save -> restore across all slots 0..np-1 through the named slot."""
        self.parallel_engine(3)
        for b in range(3):
            name = f"slot-{b}.bin"
            s, out = self.post(f"/slots/{b}?action=save", {"filename": name})
            self.assertEqual((s, out.get("id_slot")), (200, b), out)
            s, out = self.post(f"/slots/{b}?action=restore", {"filename": name})
            self.assertEqual((s, out.get("id_slot")), (200, b), out)
        sent = self.engine.proc.sent
        self.assertEqual(len(sent), 6)
        self.assertEqual([Path(x.split()[2]).name for x in sent[::2]],
                         [f"slot-{b}.bin" for b in range(3)])

    def parallel_engine(self, slots=2):
        """The mock engine as a batch server: `slots` batch slots, each with a session the engine can file."""
        self.engine.batch = slots
        self.engine.info = {"slot_files": str(slots)}
        self.engine.slot_cv = threading.Condition()
        self.engine.ctl = threading.Lock()
        self.engine.slot_busy = [False] * slots
        self.engine.slot_claims, self.engine.slot_releasing = set(), set()
        self.engine._orphan_seen = {}
        self.engine.slot_held = [[] for _ in range(slots)]
        self.engine.slot_prompt = [[] for _ in range(slots)]
        self.engine.slot_used = [0.0] * slots

        def undo():
            self.engine.batch = 0
            self.engine.info = {}
        self.addCleanup(undo)

    def test_an_op_id_runs_once_and_its_terminal_answer_is_read_again(self):
        """: a retry with the same op_id and payload reads the terminal answer; the slot file is written once."""
        cap = self.get("/slot-operations")[1]
        op = {"op_id": "11111111-2222-3333-4444-555555555555", "owner_seq": cap["next_seq"],
              "engine_epoch": cap["engine_epoch"], "engine_id": cap["engine_id"]}
        s, b = self.post("/slots/0?action=save", {"filename": "once.bin", **op})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["op"]["status"], "completed")
        self.assertEqual(len(self.engine.proc.sent), 1)
        s, again = self.post("/slots/0?action=save", {"filename": "once.bin", **op})
        self.assertEqual(s, 200, again)
        self.assertEqual(again["op"]["status"], "completed")
        self.assertEqual(len(self.engine.proc.sent), 1, "the retry never reached the engine")
        # the same op_id with another payload is a conflict, not a retry
        s, conflict = self.post("/slots/0?action=save", {"filename": "other.bin", **op})
        self.assertEqual(s, 409, conflict)
        # its answer is kept until the owner acks it
        s, one = self.get("/slot-operations/" + op["op_id"])
        self.assertEqual((s, one["status"]), (200, "completed"))
        self.assertEqual(self.post("/slot-operations/%s/ack" % op["op_id"],
                                   {"owner": cap["owner"], "engine_id": cap["engine_id"],
                                    "engine_epoch": cap["engine_epoch"], "owner_seq": op["owner_seq"]})[0], 204)
        self.assertEqual(self.get("/slot-operations/" + op["op_id"])[0], 404)
        # the ack frees the next sequence number
        self.assertEqual(self.get("/slot-operations")[1]["next_seq"], op["owner_seq"] + 1)

    def test_a_retry_before_the_terminal_answer_is_a_202(self):
        """A5: the same op_id again while the operation still runs answers its status (202), not a 200 with an
        empty body - which a client would read as a completed operation that saved nothing."""
        cap = self.get("/slot-operations")[1]
        op = {"op_id": "01020304-0506-0708-090a-0b0c0d0e0f10", "owner_seq": cap["next_seq"],
              "engine_epoch": cap["engine_epoch"], "engine_id": cap["engine_id"]}
        self.engine.script = [0.5, "SAVED 1 2 3.0\n"]          # the save takes half a second
        first = {}
        t = threading.Thread(target=lambda: first.update(r=self.post("/slots/0?action=save",
                                                                     {"filename": "later.bin", **op})))
        t.start()
        time.sleep(0.15)
        s, again = self.post("/slots/0?action=save", {"filename": "later.bin", **op})
        self.assertEqual(s, 202, again)
        self.assertEqual(again["op"]["status"], "running")
        self.assertNotIn("n_saved", again)
        t.join(10)
        self.assertEqual(first["r"][0], 200)
        s, done = self.post("/slots/0?action=save", {"filename": "later.bin", **op})
        self.assertEqual(s, 200)
        self.assertEqual(done["op"]["status"], "completed")
        self.assertEqual(len(self.engine.proc.sent), 1, "neither the retry nor the read-again ran the save")

    def test_a_stale_epoch_or_sequence_is_refused(self):
        cap = self.get("/slot-operations")[1]
        base = {"owner_seq": cap["next_seq"], "engine_epoch": cap["engine_epoch"], "engine_id": cap["engine_id"]}
        s, b = self.post("/slots/0?action=save",
                         {"filename": "stale.bin", "op_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                          **base, "engine_epoch": "00000000-0000-0000-0000-000000000000"})
        self.assertEqual(s, 409, b)
        s, b = self.post("/slots/0?action=save",
                         {"filename": "stale.bin", "op_id": "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                          **base, "owner_seq": cap["next_seq"] + 5})
        self.assertEqual(s, 409, b)
        self.assertEqual(self.engine.proc.sent, [])

    def test_a_failed_operation_is_terminal_too(self):
        cap = self.get("/slot-operations")[1]
        self.engine.fail = True
        s, b = self.post("/slots/0?action=save", {"filename": "fail.bin", "op_id": "99999999-8888-7777-6666-555555555555",
                                                  "owner_seq": cap["next_seq"], "engine_epoch": cap["engine_epoch"]})
        self.assertEqual(s, 400, b)          # the engine's SERR, as an error with its kind
        self.assertIn("no complete session", b["error"]["message"])
        op = self.get("/slot-operations/99999999-8888-7777-6666-555555555555")[1]
        self.assertEqual(op["status"], "failed")
        self.assertIn("no complete session", op["error"])
        self.assertEqual(self.post("/slot-operations/99999999-8888-7777-6666-555555555555/ack",
                                   {"owner": cap["owner"], "engine_id": cap["engine_id"],
                                    "engine_epoch": cap["engine_epoch"], "owner_seq": cap["next_seq"]})[0], 204)

    def test_ack_of_a_running_operation_is_refused(self):
        cap = self.get("/slot-operations")[1]
        self.engine.script = [0.5, "SAVED 1 2 3.0\n"]
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.post(
            "/slots/0?action=save", {"filename": "run.bin", "op_id": "12341234-1234-1234-1234-123412341234",
                                     "owner_seq": cap["next_seq"], "engine_epoch": cap["engine_epoch"]})))
        t.start()
        time.sleep(0.15)
        s, b = self.post("/slot-operations/12341234-1234-1234-1234-123412341234/ack",
                         {"owner": cap["owner"], "engine_id": cap["engine_id"],
                          "engine_epoch": cap["engine_epoch"], "owner_seq": cap["next_seq"]})
        self.assertEqual(s, 409, b)
        t.join(10)
        self.assertEqual(out["r"][0], 200)

    def test_a_full_ledger_refuses_with_503(self):
        """ (): the admission cardinality of the slot operation ledger: with no room for another unacked
        operation the request is refused with a 503 (and retried later), never run without a record."""
        from serve.server_parts.slot_operations import SlotOperationRegistry
        cap = self.get("/slot-operations")[1]
        saved = self.svc.slot_ops
        full = SlotOperationRegistry(cap["engine_id"], owner=cap["owner"], epoch=cap["engine_epoch"], capacity=1)
        self.svc.slot_ops = full
        try:
            first = {"op_id": "11111111-1111-1111-1111-111111111111", "owner_seq": 1,
                     "engine_epoch": cap["engine_epoch"], "engine_id": cap["engine_id"]}
            engine_calls = len(self.engine.proc.sent)
            s, b = self.post("/slots/0?action=save", {"filename": "one.bin", **first})
            self.assertEqual(s, 200, b)
            # the first answer is terminal and unacked (still in the ledger, its seq not acknowledged yet): no room
            # for a second one
            s, b = self.post("/slots/0?action=save", {"filename": "two.bin", "op_id": "22222222-2222-2222-2222-222222222222",
                                                     "owner_seq": 1, "engine_epoch": cap["engine_epoch"],
                                                     "engine_id": cap["engine_id"]})
            self.assertEqual(s, 503, b)
            self.assertIn("capacity", b["error"]["message"])
            self.assertEqual(len(self.engine.proc.sent), engine_calls + 1, "the refused one never reached the engine")
            self.assertIsNone(full.get("22222222-2222-2222-2222-222222222222"))
        finally:
            self.svc.slot_ops = saved

    def test_slot_operations_need_a_slot_save_path(self):
        saved = self.svc.slot_save_path
        self.svc.slot_save_path = None
        try:
            self.assertEqual(self.get("/slot-operations")[0], 501)
        finally:
            self.svc.slot_save_path = saved

    def test_parallel_restore_updates_the_slot_the_server_shows(self):
        """: a restore into slot 1 replaces what the server believes slot 1 holds; it reads the
        RESTORED parser's token count (not a fabricated `ids` list) and tolerates a fake engine without
        kv_occupancy."""
        self.parallel_engine()
        self.assertFalse(hasattr(self.engine, "kv_occupancy"))
        self.post("/slots/1?action=save", {"filename": "held.bin"})
        s, b = self.post("/slots/1?action=restore", {"filename": "held.bin"})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["n_restored"], 62993)
        self.assertEqual(len(self.engine.slot_held[1]), 62993)
        self.assertEqual(self.engine.slot_prompt[1], [])

    def test_kvslot_protocol_reports_shared_cow_without_duplicating_cells(self):
        """KVSLOT: real per-slot cells from the engine; shared CoW pages are logical in seq_cells,
        exclusive in occupancy so summing slots never counts the shared prefix twice."""
        from serve.kv_occupancy import KVOccupancy
        self.parallel_engine(2)
        self.engine.slot_live = [None, None]
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)
        self.engine.kv_occupancy = KVOccupancy(2)
        self.engine.kv_capacity = {}

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
        self.addCleanup(cleanup)
        # slot 0 and slot 1 share a CoW prefix: each holds 10 logical pages, owns 4 exclusive;
        # the arena has 8 physical pages used of 16 (page_size 4 cells).
        self.engine._handle_kvslot("KVSLOT 0 10 4 8 16 4\n")
        self.engine._handle_kvslot("KVSLOT 1 10 4 8 16 4\n")
        self.engine.kv_occupancy.observe(0, 999)   # token estimate must not overwrite engine cells
        slots = self.get("/slots")[1]
        self.assertEqual([s["kv_occupancy"]["occupied_cells"] for s in slots], [16, 16])
        self.assertEqual([s["kv_occupancy"]["peak_cells"] for s in slots], [16, 16])
        self.assertEqual([s["kv_capacity"]["seq_cells"] for s in slots], [40, 40])
        self.assertEqual([s["kv_capacity"]["seq_exclusive_cells"] for s in slots], [16, 16])
        # No duplication: two slots' exclusive occupancy equals the arena's 8 used pages once.
        self.assertEqual(sum(s["kv_occupancy"]["occupied_cells"] for s in slots),
                         self.engine.kv_capacity[0]["used_pages"] * self.engine.kv_capacity[0]["page_size"])
        self.assertEqual(self.engine.kv_capacity[0]["total_pages"], 16)

    def test_paged_restore_kvslot_and_callback_order_is_deterministic(self):
        """ : RESTORED's token callback and the engine KVSLOT sample yield the same 8/8
        (2 pages x 4 cells) whichever one is processed first."""
        from serve.kv_occupancy import KVOccupancy
        self.parallel_engine(2)
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)
        prev_main = getattr(self.engine, "kv_main_capacity", None)

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
            if prev_main is None:
                self.engine.__dict__.pop("kv_main_capacity", None)
            else:
                self.engine.kv_main_capacity = prev_main
        self.addCleanup(cleanup)
        for order in ("pump_first", "callback_first"):
            with self.subTest(order=order):
                self.engine.kv_occupancy = KVOccupancy(2)
                self.engine.kv_capacity = {}
                self.engine.kv_main_capacity = None
                self.engine.slot_live = [None, None]
                r = {"tokens": 5, "bytes": 10, "ms": 1.0}
                lines = ("KVSLOT 1 2 2 2 8 4\n",)
                if order == "pump_first":
                    self.engine._handle_kvslot(lines[0])
                    self.svc._after_slot_file(1, "restore", "x.bin", r)
                else:
                    self.svc._after_slot_file(1, "restore", "x.bin", r)
                    self.engine._handle_kvslot(lines[0])
                self.assertEqual(self.engine.kv_occupancy.view(1),
                                 {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})
                self.assertEqual(self.engine.kv_capacity[1]["seq_exclusive_cells"], 8)

    def test_restore_fallback_cannot_erase_a_kvslot_that_arrives_between_check_and_write(self):
        """ : a 5-token restore with a 2-page x 4-cell KVSLOT must end at 8/8 in solo and batch.
        The hook forces the old interleaving (KVSLOT applied after engine_reported() returned False
        and before the fallback write); the atomic check-and-write must keep the engine sample."""
        from serve.kv_occupancy import KVOccupancy
        for batch in (0, 2):
            with self.subTest(batch=batch):
                if batch:
                    self.parallel_engine(batch)
                else:
                    self.engine.batch = 0
                    self.engine.info = {}
                had_occ = hasattr(self.engine, "kv_occupancy")
                prev_occ = getattr(self.engine, "kv_occupancy", None)
                prev_cap = getattr(self.engine, "kv_capacity", None)
                prev_main = getattr(self.engine, "kv_main_capacity", None)

                def cleanup():
                    if had_occ:
                        self.engine.kv_occupancy = prev_occ
                    else:
                        self.engine.__dict__.pop("kv_occupancy", None)
                    if prev_cap is None:
                        self.engine.__dict__.pop("kv_capacity", None)
                    else:
                        self.engine.kv_capacity = prev_cap
                    if prev_main is None:
                        self.engine.__dict__.pop("kv_main_capacity", None)
                    else:
                        self.engine.kv_main_capacity = prev_main
                self.addCleanup(cleanup)
                slots = max(1, batch)
                self.engine.kv_occupancy = KVOccupancy(slots)
                self.engine.kv_capacity = {}
                self.engine.kv_main_capacity = None
                self.engine.slot_live = [None] * slots
                slot = 1 if batch else 0
                occ = self.engine.kv_occupancy
                orig = occ.engine_reported
                applied = []

                def racing_engine_reported(b, _orig=orig, _applied=applied, _slot=slot):
                    res = _orig(b)
                    if not res:
                        # KVSLOT lands between the old check and the fallback write
                        self.engine._handle_kvslot(f"KVSLOT {_slot} 2 2 2 8 4\n")
                        _applied.append(True)
                    return res

                occ.engine_reported = racing_engine_reported
                self.svc._after_slot_file(slot, "restore", "x.bin",
                                          {"tokens": 5, "bytes": 10, "ms": 1.0})
                if not applied:
                    self.engine._handle_kvslot(f"KVSLOT {slot} 2 2 2 8 4\n")
                self.assertEqual(occ.view(slot),
                                 {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})
                self.assertEqual(self.engine.kv_capacity[slot]["seq_exclusive_cells"], 8)

    def test_disjoint_cow_groups_count_each_shared_page_once(self):
        """ : four slots in two disjoint CoW pairs (each sharing 3 pages of 4 cells, used=6)
        publish 24 physical cells split fairly (6 per slot, pair sums 12/12), not 24/0 on the first pair."""
        from serve.kv_occupancy import KVOccupancy
        self.parallel_engine(4)
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)
        prev_main = getattr(self.engine, "kv_main_capacity", None)

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
            if prev_main is None:
                self.engine.__dict__.pop("kv_main_capacity", None)
            else:
                self.engine.kv_main_capacity = prev_main
        self.addCleanup(cleanup)
        self.engine.kv_occupancy = KVOccupancy(4)
        self.engine.kv_capacity = {}
        self.engine.kv_main_capacity = None
        self.engine.slot_live = [None] * 4
        for s in range(4):
            self.engine._handle_kvslot(f"KVSLOT {s} 3 0 6 8 4\n")
        self.engine._handle_kvslot("KVSLOT main 0 0 6 8 4\n")
        slots = self.get("/slots")[1]
        cells = [s["kv_occupancy"]["occupied_cells"] for s in slots]
        self.assertEqual(cells, [6, 6, 6, 6])
        self.assertEqual([cells[0] + cells[1], cells[2] + cells[3]], [12, 12])
        self.assertEqual(sum(cells), 24)
        self.assertEqual([s["kv_capacity"]["seq_exclusive_cells"] for s in slots], [0, 0, 0, 0])
        self.assertEqual([s["kv_capacity"]["seq_cells"] for s in slots], [12, 12, 12, 12])

    def test_disjoint_cow_groups_split_proportionally_by_shared_demand(self):
        """ : a 3-page pair and a 1-page pair (used=4) split 12/4 cells between pairs
        (6/6 and 2/2 per slot), keeping the arena total at 16 cells."""
        from serve.kv_occupancy import KVOccupancy
        self.parallel_engine(4)
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)
        prev_main = getattr(self.engine, "kv_main_capacity", None)

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
            if prev_main is None:
                self.engine.__dict__.pop("kv_main_capacity", None)
            else:
                self.engine.kv_main_capacity = prev_main
        self.addCleanup(cleanup)
        self.engine.kv_occupancy = KVOccupancy(4)
        self.engine.kv_capacity = {}
        self.engine.kv_main_capacity = None
        self.engine.slot_live = [None] * 4
        for s in (0, 1):
            self.engine._handle_kvslot(f"KVSLOT {s} 3 0 4 8 4\n")
        for s in (2, 3):
            self.engine._handle_kvslot(f"KVSLOT {s} 1 0 4 8 4\n")
        self.engine._handle_kvslot("KVSLOT main 0 0 4 8 4\n")
        slots = self.get("/slots")[1]
        cells = [s["kv_occupancy"]["occupied_cells"] for s in slots]
        self.assertEqual(cells, [6, 6, 2, 2])
        self.assertEqual([cells[0] + cells[1], cells[2] + cells[3]], [12, 4])
        self.assertEqual(sum(cells), 16)

    def test_shared_cow_pages_count_once_and_release_refreshes_the_peer(self):
        """ : A and B sharing 3 physical pages have zero exclusive each; /slots charges the
        3 shared physical pages once, and releasing B makes A's 3 pages exclusive in its snapshot."""
        from serve.kv_occupancy import KVOccupancy
        self.parallel_engine(2)
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
        self.addCleanup(cleanup)
        self.engine.kv_occupancy = KVOccupancy(2)
        self.engine.kv_capacity = {}
        self.engine.slot_live = [None, None]
        self.engine._handle_kvslot("KVSLOT 0 3 0 3 8 4\n")
        self.engine._handle_kvslot("KVSLOT 1 3 0 3 8 4\n")
        slots = self.get("/slots")[1]
        self.assertEqual([s["kv_occupancy"]["occupied_cells"] for s in slots], [6, 6])
        self.assertEqual(sum(s["kv_occupancy"]["occupied_cells"] for s in slots), 12)
        self.assertEqual([s["kv_capacity"]["seq_exclusive_cells"] for s in slots], [0, 0])
        self.assertEqual([s["kv_capacity"]["seq_cells"] for s in slots], [12, 12])
        # B releases its shared references; A's 3 pages become exclusive (engine re-emits both).
        self.engine._handle_kvslot("KVSLOT 1 0 0 3 8 4\n")
        self.engine._handle_kvslot("KVSLOT 0 3 3 3 8 4\n")
        slots = self.get("/slots")[1]
        self.assertEqual(sum(s["kv_occupancy"]["occupied_cells"] for s in slots), 12)
        self.assertEqual(slots[0]["kv_capacity"]["seq_exclusive_cells"], 12)
        self.assertEqual(slots[0]["kv_occupancy"]["occupied_cells"], 12)
        self.assertEqual(slots[1]["kv_capacity"]["seq_exclusive_cells"], 0)
        self.assertEqual(slots[1]["kv_occupancy"]["occupied_cells"], 0)

    def test_main_session_kvslot_never_overwrites_batch_slot_zero(self):
        """ : the working session is `KVSLOT main`; in batch it is not slot 0, while in solo
        the main session is the only slot."""
        from serve.kv_occupancy import KVOccupancy
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)
        prev_main = getattr(self.engine, "kv_main_capacity", None)

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
            if prev_main is None:
                self.engine.__dict__.pop("kv_main_capacity", None)
            else:
                self.engine.kv_main_capacity = prev_main
        self.addCleanup(cleanup)
        self.parallel_engine(2)
        self.engine.kv_occupancy = KVOccupancy(2)
        self.engine.kv_capacity = {}
        self.engine.kv_main_capacity = None
        self.engine.slot_live = [None, None]
        self.engine._handle_kvslot("KVSLOT 0 5 5 5 8 4\n")
        self.engine._handle_kvslot("KVSLOT main 0 0 5 8 4\n")
        self.assertEqual(self.engine.kv_occupancy.view(0),
                         {"occupied_cells": 20, "peak_cells": 20, "limit_cells": None})
        self.assertEqual(self.engine.kv_capacity[0]["seq_exclusive_cells"], 20)
        self.assertEqual(self.engine.kv_main_capacity["seq_cells"], 0)
        # solo: batch 0/1, main is slot 0
        self.engine.batch = 0
        self.engine.kv_occupancy = KVOccupancy(1)
        self.engine.kv_capacity = {}
        self.engine._handle_kvslot("KVSLOT main 2 2 2 8 4\n")
        self.assertEqual(self.engine.kv_occupancy.view(0),
                         {"occupied_cells": 8, "peak_cells": 8, "limit_cells": None})
        self.assertEqual(self.engine.kv_capacity[0]["seq_exclusive_cells"], 8)

    def test_kvslot_owned_micro_pages_exact_pair_and_trio(self):
        """ : engine-owned fractions close exactly for a disjoint pair and trio (page_size 2).
        Pair shares 6 pages -> each slot owns 3 pages (6 cells), pair sum 12; trio shares 6 pages
        -> each owns 2 pages (4 cells), trio sum 12; arena total is 24 cells with zero heuristic."""
        from serve.kv_occupancy import KVOccupancy
        self.parallel_engine(5)
        had_occ = hasattr(self.engine, "kv_occupancy")
        prev_occ = getattr(self.engine, "kv_occupancy", None)
        prev_cap = getattr(self.engine, "kv_capacity", None)
        prev_main = getattr(self.engine, "kv_main_capacity", None)

        def cleanup():
            if had_occ:
                self.engine.kv_occupancy = prev_occ
            else:
                self.engine.__dict__.pop("kv_occupancy", None)
            if prev_cap is None:
                self.engine.__dict__.pop("kv_capacity", None)
            else:
                self.engine.kv_capacity = prev_cap
            if prev_main is None:
                self.engine.__dict__.pop("kv_main_capacity", None)
            else:
                self.engine.kv_main_capacity = prev_main
        self.addCleanup(cleanup)
        self.engine.kv_occupancy = KVOccupancy(5)
        self.engine.kv_capacity = {}
        self.engine.kv_main_capacity = None
        self.engine.slot_live = [None] * 5
        for s in (0, 1):  # pair: 6 pages at refcount 2 -> 3.0 pages = 6 cells each
            self.engine._handle_kvslot(f"KVSLOT {s} 6 0 12 24 2 3000000\n")
        for s in (2, 3, 4):  # trio: 6 pages at refcount 3 -> 2.0 pages = 4 cells each
            self.engine._handle_kvslot(f"KVSLOT {s} 6 0 12 24 2 1999998\n")
        self.engine._handle_kvslot(f"KVSLOT main 0 0 12 24 2 0\n")
        slots = self.get("/slots")[1]
        cells = [s["kv_occupancy"]["occupied_cells"] for s in slots]
        self.assertEqual(cells, [6, 6, 4, 4, 4])
        self.assertEqual(cells[0] + cells[1], 12)
        self.assertEqual(cells[2] + cells[3] + cells[4], 12)
        self.assertEqual(sum(cells), 24)

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

    def test_waits_for_a_running_request(self):
        """A save never interleaves with a generation: it takes the same FIFO."""
        self.svc.fifo.acquire()
        out = {}
        t = threading.Thread(target=lambda: out.update(r=self.post("/slots/0?action=save", {"filename": "f.bin"})))
        t.start()
        t.join(0.5)
        self.assertTrue(t.is_alive())
        self.assertEqual(self.engine.proc.sent, [])
        self.svc.fifo.release()
        t.join(10)
        self.assertEqual(out["r"][0], 200)


if __name__ == "__main__":
    unittest.main()
