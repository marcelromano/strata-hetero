"""serve/test_engine_epoch.py -  ( §4 / engine state): engine_epoch rotates on engine restart.

CPU only: a FakeEngine stands in for `strata --serve`.  On restart the engine has a new, empty KV, so
`Service.ensure_loaded()` rotates the slot-operation ledger's `engine_epoch` and fails closed every
operation of the previous epoch (with a clear reason).  Without a restart the epoch stays constant.

    python -m unittest serve.test_engine_epoch -v
"""
from __future__ import annotations

import json
import queue
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, serve  # noqa: E402
from serve.server_parts.slot_operations import (ENGINE_RESTART_ERROR, SlotOperationRegistry,  # noqa: E402
                                                is_uuid, new_epoch)
from serve.test_slots import FakeEngine, FakeProc  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class RestartingEngine(FakeEngine):
    """FakeEngine whose restart() mirrors the real one's empty KV and monotonic slot_kv_gen."""

    def __init__(self):
        super().__init__()
        self.restarts = 0

    def restart(self):
        self.restarts += 1
        self.ended = False
        self.unloaded = False
        self.script = None
        self.fail = False
        self.lines = queue.Queue()
        self.proc = FakeProc(self)
        gens = getattr(self, "slot_kv_gen", None)
        if isinstance(gens, list):
            self.slot_kv_gen = [int(g) + 1 for g in gens]
        else:
            self.slot_kv_gen = [0] * max(1, self.batch)


class EpochRegistry(unittest.TestCase):
    """Registry-level tests: epoch rotation and fail-closed semantics, no HTTP."""

    def test_rotate_epoch_changes_epoch_and_fails_open_operations_with_a_reason(self):
        reg = SlotOperationRegistry("strata", owner="proxy", epoch="11111111-2222-3333-4444-555555555555")
        old = reg.epoch
        code, op = reg.submit("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "proxy", "strata", old, 1,
                              "save", 0, "a.bin")
        self.assertEqual(code, SlotOperationRegistry.CREATED)
        reg.set_status(op.op_id, "running")
        reg.capture_kv_gen(op.op_id, 3)
        new = reg.rotate_epoch()
        self.assertNotEqual(new, old)
        self.assertTrue(is_uuid(new))
        self.assertEqual(reg.capability()["engine_epoch"], new)
        # the operation is terminal failed, with an explicit reason (never a stale success)
        got = reg.get(op.op_id)
        self.assertTrue(got.terminal())
        self.assertEqual(got.status, "failed")
        self.assertIn("engine restarted", got.error)
        self.assertEqual(ENGINE_RESTART_ERROR, got.error)
        self.assertIsNone(got.result)
        self.assertIsNotNone(got.ended)
        # a retry of the old op / old epoch is refused; an ack with the old epoch changes nothing
        for code in (reg.submit(op.op_id, "proxy", "strata", old, 1, "save", 0, "a.bin")[0],
                     reg.submit("12341234-1234-1234-1234-123412341234", "proxy", "strata", old, 1,
                                "save", 0, "b.bin")[0]):
            self.assertEqual(code, SlotOperationRegistry.OLD_EPOCH)
        self.assertEqual(reg.ack("proxy", op.op_id, old, 1), SlotOperationRegistry.OLD_EPOCH)
        self.assertEqual(reg.capability()["next_seq"], 1)

    def test_rotate_epoch_also_invalidates_completed_but_unacked_operations(self):
        reg = SlotOperationRegistry("strata", owner="proxy")
        old = reg.epoch
        code, op = reg.submit("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "proxy", "strata", old, 1,
                              "restore", 0, "a.bin")
        self.assertEqual(code, SlotOperationRegistry.CREATED)
        reg.finish(op.op_id, "completed", {"n_restored": 1})
        reg.rotate_epoch()
        got = reg.get(op.op_id)
        self.assertEqual(got.status, "failed")
        self.assertIsNone(got.result)
        self.assertIn("engine restarted", got.error)
        self.assertEqual(reg.submit(op.op_id, "proxy", "strata", old, 1, "restore", 0, "a.bin")[0],
                         SlotOperationRegistry.OLD_EPOCH)

    def test_without_rotation_epoch_is_constant_and_ack_advances_next_seq(self):
        reg = SlotOperationRegistry("strata", owner="proxy", epoch="11111111-2222-3333-4444-555555555555")
        epoch = reg.epoch
        for seq, op_id in ((1, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee"),
                           (2, "bbbbbbbb-cccc-dddd-eeee-ffffffffffff")):
            self.assertEqual(reg.capability()["engine_epoch"], epoch)
            code, op = reg.submit(op_id, "proxy", "strata", epoch, seq, "save", 0, f"{seq}.bin")
            self.assertEqual(code, SlotOperationRegistry.CREATED)
            reg.finish(op_id, "completed", {"n_saved": 1})
            self.assertEqual(reg.submit(op_id, "proxy", "strata", epoch, seq, "save", 0, f"{seq}.bin")[0],
                             SlotOperationRegistry.EXACT_RETRY)
            self.assertEqual(reg.ack("proxy", op_id, epoch, seq), SlotOperationRegistry.ACCEPTED)
            self.assertEqual(reg.capability()["next_seq"], seq + 1)
        self.assertEqual(reg.epoch, epoch)

    def test_old_epoch_ack_never_advances_next_seq(self):
        reg = SlotOperationRegistry("strata", owner="proxy", epoch="11111111-2222-3333-4444-555555555555")
        old = reg.epoch
        code, op = reg.submit("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee", "proxy", "strata", old, 1,
                              "save", 0, "a.bin")
        self.assertEqual(code, SlotOperationRegistry.CREATED)
        reg.finish(op.op_id, "completed", {"n_saved": 1})
        reg.rotate_epoch()
        self.assertEqual(reg.capability()["next_seq"], 1)
        # acknowledging an old-epoch op, with either epoch, is a no-op for the new epoch's sequence
        self.assertEqual(reg.ack("proxy", op.op_id, old, 1), SlotOperationRegistry.OLD_EPOCH)
        self.assertEqual(reg.ack("proxy", op.op_id, reg.epoch, 1), SlotOperationRegistry.OLD_EPOCH)
        self.assertEqual(reg.capability()["next_seq"], 1)
        code, op2 = reg.submit("bbbbbbbb-cccc-dddd-eeee-ffffffffffff", "proxy", "strata",
                               reg.epoch, 1, "save", 0, "b.bin")
        self.assertEqual(code, SlotOperationRegistry.CREATED)
        reg.finish(op2.op_id, "completed", {"n_saved": 2})
        self.assertEqual(reg.ack("proxy", op2.op_id, reg.epoch, 1), SlotOperationRegistry.ACCEPTED)
        self.assertEqual(reg.capability()["next_seq"], 2)


class EpochHTTP(unittest.TestCase):
    """End-to-end over HTTP with a fake engine: restart rotates the capability's engine_epoch."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.engine = RestartingEngine()
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.slot_save_path = self.dir.name
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.dir.cleanup()

    def get(self, path):
        try:
            with urllib.request.urlopen(self.base + path, timeout=30) as r:
                raw = r.read()
                return r.status, (json.loads(raw) if raw else {})
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read() or b"{}")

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

    def op_for(self, cap, op_id, **extra):
        op = {"op_id": op_id, "owner": cap["owner"], "engine_id": cap["engine_id"],
              "engine_epoch": cap["engine_epoch"], "owner_seq": cap["next_seq"]}
        op.update(extra)
        return op

    def ack(self, op, epoch=None):
        return self.post("/slot-operations/%s/ack" % op["op_id"],
                         {"owner": op["owner"], "engine_id": op["engine_id"],
                          "engine_epoch": epoch or op["engine_epoch"], "owner_seq": op["owner_seq"]})[0]

    def restart_engine(self):
        """The real restart path: the engine died, so the next load calls ensure_loaded() -> engine.restart()."""
        self.engine.ended = True
        with self.svc.fifo:
            self.svc.ensure_loaded()
        self.assertEqual(self.engine.restarts, 1)

    def test_engine_restart_rotates_epoch_and_fail_closes_the_previous_epoch(self):
        cap1 = self.get("/slot-operations")[1]
        old = cap1["engine_epoch"]
        op = self.op_for(cap1, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        s, b = self.post("/slots/0?action=save", {"filename": "before.bin", **op})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["op"]["engine_epoch"], old)
        self.assertEqual(self.get("/slot-operations")[1]["engine_epoch"], old)

        self.restart_engine()
        cap2 = self.get("/slot-operations")[1]
        self.assertNotEqual(cap2["engine_epoch"], old)
        self.assertEqual(cap2["state_contract"], cap1["state_contract"])
        self.assertEqual(cap2["kv_gen"], {"0": 1}, "restart advanced kv_gen, never reset it")

        # the unacked operation of the previous epoch is now failed with a clear reason
        st, got = self.get("/slot-operations/" + op["op_id"])
        self.assertEqual((st, got["status"]), (200, "failed"))
        self.assertEqual(got["engine_epoch"], old)
        self.assertIn("engine restarted", got["error"])
        self.assertIsNone(got["result"])

        # retry of the old op_id, or any op with the old epoch, is refused with an explicit 409
        s, b = self.post("/slots/0?action=save", {"filename": "before.bin", **op})
        self.assertEqual(s, 409, b)
        self.assertIn("engine restarted", b["error"]["message"])
        new_op = self.op_for(cap1, "bbbbbbbb-cccc-dddd-eeee-ffffffffffff")
        s, b = self.post("/slots/0?action=save", {"filename": "old.bin", **new_op})
        self.assertEqual(s, 409, b)
        self.assertIn("engine_epoch", b["error"]["message"])
        self.assertEqual(self.ack(op, cap2["engine_epoch"]), 204, "old-epoch ack is a no-op")
        self.assertEqual(self.get("/slot-operations")[1]["next_seq"], cap1["next_seq"])

        # the owner can proceed under the new epoch with the current capability
        fresh = self.op_for(self.get("/slot-operations")[1], "cccccccc-dddd-eeee-ffff-111111111111")
        self.assertEqual(fresh["engine_epoch"], cap2["engine_epoch"])
        s, b = self.post("/slots/0?action=save", {"filename": "after.bin", **fresh})
        self.assertEqual(s, 200, b)
        self.assertEqual(b["op"]["engine_epoch"], cap2["engine_epoch"])
        self.assertEqual(self.ack(fresh), 204)
        self.assertEqual(self.get("/slot-operations")[1]["next_seq"], fresh["owner_seq"] + 1)

    def test_engine_dies_during_save_then_restart_fails_the_open_operation(self):
        cap = self.get("/slot-operations")[1]
        op = self.op_for(cap, "aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee")
        self.engine.script = [None]          # the engine process ends while the SAVE is in flight
        s, b = self.post("/slots/0?action=save", {"filename": "dying.bin", **op})
        self.assertEqual(s, 500, b)
        got = self.get("/slot-operations/" + op["op_id"])[1]
        self.assertEqual(got["status"], "failed")

        self.restart_engine()
        cap2 = self.get("/slot-operations")[1]
        self.assertNotEqual(cap2["engine_epoch"], cap["engine_epoch"])
        got = self.get("/slot-operations/" + op["op_id"])[1]
        self.assertEqual(got["status"], "failed")
        self.assertIn("engine restarted", got["error"])
        s, b = self.post("/slots/0?action=save", {"filename": "dying.bin", **op})
        self.assertEqual(s, 409, b)
        self.assertIn("engine restarted", b["error"]["message"])

    def test_epoch_is_constant_without_a_restart(self):
        cap = self.get("/slot-operations")[1]
        epoch = cap["engine_epoch"]
        for i, op_id in enumerate(("aaaaaaaa-bbbb-cccc-dddd-eeeeeeeeeeee",
                                   "bbbbbbbb-cccc-dddd-eeee-ffffffffffff")):
            self.assertEqual(self.get("/slot-operations")[1]["engine_epoch"], epoch)
            op = self.op_for(self.get("/slot-operations")[1], op_id)
            s, b = self.post("/slots/0?action=save", {"filename": f"stay-{i}.bin", **op})
            self.assertEqual(s, 200, b)
            self.assertEqual(b["op"]["engine_epoch"], epoch)
            self.assertEqual(self.ack(op), 204)
        self.assertEqual(self.engine.restarts, 0)
        self.assertEqual(self.get("/slot-operations")[1]["engine_epoch"], epoch)


if __name__ == "__main__":
    unittest.main()
