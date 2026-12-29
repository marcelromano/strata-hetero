""": one SAVE at a time (a lease), and the server's refusal when another holds it.  No GPU, no model."""
from __future__ import annotations

import threading
import time
import unittest
from unittest import mock

from serve import session_save_arbitration as arb


class Lease(unittest.TestCase):
    def test_one_holder_and_a_release(self):
        lease = arb.SaveLease()
        self.assertFalse(lease.held())
        self.assertTrue(lease.acquire(0, holder="a"))
        self.assertTrue(lease.held())
        self.assertEqual(lease.holder(), "a")
        self.assertFalse(lease.acquire(0))           # a second one, without waiting
        lease.release()
        self.assertFalse(lease.held())
        self.assertTrue(lease.acquire(0, holder="b"))
        lease.release()

    def test_the_second_waits_and_gets_it_after_the_release(self):
        lease = arb.SaveLease()
        self.assertTrue(lease.acquire())
        got = []
        t = threading.Thread(target=lambda: got.append(lease.acquire(5.0, holder="second")))
        t.start()
        time.sleep(0.1)
        self.assertEqual(got, [])                   # still waiting
        lease.release()
        t.join(5)
        self.assertEqual(got, [True])
        self.assertEqual(lease.holder(), "second")
        lease.release()

    def test_a_timeout_refuses_instead_of_waiting_forever(self):
        lease = arb.SaveLease()
        self.assertTrue(lease.acquire())
        t0 = time.monotonic()
        self.assertFalse(lease.acquire(0.2))
        self.assertGreaterEqual(time.monotonic() - t0, 0.15)
        lease.release()

    def test_release_without_acquire_is_a_program_error(self):
        with self.assertRaises(RuntimeError):
            arb.SaveLease().release()

    def test_run_exclusive_returns_the_result_and_releases_on_an_error(self):
        lease = arb.SaveLease()
        self.assertEqual(arb.run_exclusive(lease, 0, lambda: 42), 42)
        self.assertFalse(lease.held())
        with self.assertRaises(ValueError):
            arb.run_exclusive(lease, 0, lambda: (_ for _ in ()).throw(ValueError("boom")))
        self.assertFalse(lease.held(), "the lease is released when the call raises")
        self.assertTrue(lease.acquire())            # ... and can be taken again
        lease.release()

    def test_run_exclusive_refuses_when_busy(self):
        lease = arb.SaveLease()
        self.assertTrue(lease.acquire(holder="first"))
        with self.assertRaises(arb.SaveBusy) as busy:
            arb.run_exclusive(lease, 0.1, lambda: 1)
        self.assertEqual(busy.exception.holder, "first")
        lease.release()

    def test_save_lease_of_makes_one_per_service(self):
        class S: pass
        s = S()
        a = arb.save_lease_of(s)
        self.assertIs(a, arb.save_lease_of(s))
        self.assertIsNot(a, arb.save_lease_of(S()))


class ServerRefusal(unittest.TestCase):
    """slot_action: a SAVE refused while another holds the lease; a RESTORE is not held."""

    def service(self):
        from serve.server import Service
        import tempfile
        svc = Service.__new__(Service)              # the slot_action fields only, no engine
        svc.model_arch = None
        svc.slot_save_path = tempfile.mkdtemp()
        svc.engine = mock.Mock(batch=0, session_save_reclaim=False)
        svc.engine.session_file.return_value = {"tokens": 7, "bytes": 100, "ms": 1.0}
        svc.status_lock = threading.Lock()
        svc.status = {"busy": False, "queued": 0}
        svc.last_request_at = 0.0
        svc.loaded = lambda: True
        svc.fifo = threading.Lock()
        svc._save_lease = None
        svc.save_wait_s = 0.0
        return svc

    def test_a_second_save_is_refused_with_memory(self):
        svc = self.service()
        lease = arb.save_lease_of(svc)
        self.assertTrue(lease.acquire(holder="first"))
        code, body = svc.slot_action("0", "save", "same.bin")
        self.assertEqual(code, 503)
        self.assertEqual(body["error"]["kind"], "memory")
        self.assertIn("another save is in progress", body["error"]["message"])
        svc.engine.session_file.assert_not_called()
        lease.release()
        code, body = svc.slot_action("0", "save", "same.bin")
        self.assertEqual(code, 200)
        self.assertEqual(body["n_saved"], 7)

    def test_a_restore_is_not_held_by_the_save_lease(self):
        svc = self.service()
        import os
        open(os.path.join(svc.slot_save_path, "same.bin"), "wb").close()
        lease = arb.save_lease_of(svc)
        self.assertTrue(lease.acquire(holder="first"))
        code, _ = svc.slot_action("0", "restore", "same.bin")
        self.assertEqual(code, 200)
        self.assertEqual(svc.engine.session_file.call_count, 1)
        lease.release()

    def test_the_lease_is_released_after_a_refusal_from_the_engine(self):
        from serve.server import SessionRefused
        svc = self.service()
        svc.engine.session_file.side_effect = SessionRefused("memory", "not enough RAM to save the session (1 MiB plus a floor of 1 MiB needed)")
        code, body = svc.slot_action("0", "save", "same.bin")
        self.assertEqual(code, 503)
        self.assertEqual(body["error"]["kind"], "memory")
        self.assertFalse(arb.save_lease_of(svc).held())
        svc.engine.session_file.side_effect = None
        code, _ = svc.slot_action("0", "save", "same.bin")
        self.assertEqual(code, 200)


if __name__ == "__main__":
    unittest.main()
