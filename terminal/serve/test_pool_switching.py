"""serve/test_pool_switching.py - the readiness, the drain lease and the request band a pool uses to switch a
model or a card in and out (N3): the state machine alone, and over HTTP against the mock engine.

    python -m unittest serve.test_pool_switching
"""
from __future__ import annotations

import http.client
import threading
import time
import json
import unittest
from pathlib import Path

from serve.frontend import ChatTemplate
from serve.server import ByteTokenizer, MockEngine, Service, serve
from serve.server_parts.switching import (LEASE_MAX_TTL_S, Readiness, band_of, lease_body)

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ChatTemplate(ROOT / "serve" / "chat_template.jinja")


class Clock:
    def __init__(self):
        self.now = 1000.0

    def __call__(self):
        return self.now


class ReadinessState(unittest.TestCase):
    def setUp(self):
        self.clock, self.r = Clock(), Readiness(clock=Clock())
        self.r._clock = self.clock

    def test_stages_follow_the_facts(self):
        self.assertEqual(self.r.stage(), "unloaded")
        self.r.begin("loading")
        self.assertEqual(self.r.stage(), "loading")
        self.r.end(True)
        self.r.set_view(loaded=True, serving=False)
        self.assertEqual(self.r.stage(), "ready")
        self.r.set_view(loaded=True, serving=True)
        self.assertEqual(self.r.stage(), "serving")
        self.r.begin("unloading")
        self.assertEqual(self.r.stage(), "unloading")
        self.r.end(True)
        self.r.set_view(loaded=False, serving=False)
        self.assertEqual(self.r.stage(), "unloaded")

    def test_a_failed_step_stays_failed_until_the_next_one(self):
        self.r.begin("loading")
        self.r.end(False, "no VRAM")
        self.assertEqual((self.r.stage(), self.r.view()["detail"]), ("failed", "no VRAM"))
        self.r.begin("loading")
        self.assertEqual(self.r.stage(), "loading")           # the next attempt clears the failure

    def test_a_lease_drains_and_expires(self):
        self.r.set_view(loaded=True, serving=False)
        lease = self.r.acquire("switch to q4", ttl_s=60)
        self.assertEqual(self.r.stage(), "draining")
        self.assertTrue(self.r.held())
        self.clock.now += 30
        self.assertEqual(self.r.renew(lease.id, 60).expires_at, self.clock.now + 60)
        self.clock.now += 61
        self.assertFalse(self.r.held())                       # not renewed: a lost pool must not drain forever
        self.assertEqual(self.r.stage(), "ready")

    def test_ttl_is_bounded(self):
        lease = self.r.acquire(ttl_s=10 ** 9)
        self.assertLessEqual(lease.expires_at - lease.granted_at, LEASE_MAX_TTL_S)
        lease = self.r.acquire(ttl_s=-5)
        self.assertGreaterEqual(lease.expires_at - lease.granted_at, 1.0)

    def test_release_and_renew_of_an_unknown_lease(self):
        lease = self.r.acquire()
        self.assertIsNone(self.r.renew("nope"))
        self.assertTrue(self.r.release(lease.id))
        self.assertFalse(self.r.release(lease.id))
        self.assertFalse(self.r.held())

    def test_view_carries_the_counts(self):
        self.r.set_view(loaded=True, serving=False, model="m")
        lease = self.r.acquire("x")
        self.r.renew(lease.id)
        self.r.refuse()
        v = self.r.view()
        self.assertEqual(v["stage"], "draining")
        self.assertEqual(v["model"], "m")
        self.assertEqual(v["counts"]["low_refused"], 1)
        self.assertEqual([x["id"] for x in v["leases"]], [lease.id])
        self.assertFalse(v["leases"][0]["expired"])


class Band(unittest.TestCase):
    def test_only_low_lowers_a_request(self):
        self.assertEqual(band_of({"x-pool-priority": "low"}), "low")
        self.assertEqual(band_of({"x-pool-priority": " LOW "}), "low")
        self.assertEqual(band_of({"x-pool-priority": "batch"}), "low")
        for h in ({}, {"x-pool-priority": "high"}, {"x-pool-priority": "lwo"}):
            self.assertEqual(band_of(h), "foreground", h)

    def test_lease_body(self):
        self.assertEqual(lease_body(None)["action"], "acquire")
        f = lease_body({"action": "renew", "id": "abc", "ttl_s": "12", "note": "n" * 400, "band": "low"})
        self.assertEqual((f["action"], f["id"], f["ttl_s"], f["band"], len(f["note"])), ("renew", "abc", 12.0, "low", 160))
        for bad in (5, {"action": "nuke"}, {"ttl_s": "soon"}, {"band": "urgent"}):
            with self.assertRaises(ValueError, msg=bad):
                lease_body(bad)


class OverHttp(unittest.TestCase):
    def setUp(self):
        tok = ByteTokenizer()
        self.svc = Service(MockEngine(tok, "ok"), tok, TEMPLATE)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        h = {"Content-Type": "application/json", **(headers or {})}
        data = json.dumps(body).encode() if body is not None else None
        try:
            c.request(method, path, body=data, headers=h)
            r = c.getresponse()
            raw = r.read()
            return r.status, json.loads(raw) if raw[:1] in (b"{", b"[") else raw
        finally:
            c.close()

    def test_readiness_reports_the_stage(self):
        code, v = self.req("GET", "/pool/readiness")
        self.assertEqual(code, 200)
        self.assertIn(v["stage"], ("ready", "unloaded"))
        for key in ("stages", "loaded", "serving", "leases", "draining", "counts"):
            self.assertIn(key, v)

    def test_lease_lifecycle(self):
        code, v = self.req("POST", "/pool/lease", {"note": "switch", "ttl_s": 60})
        self.assertEqual(code, 200)
        lid = v["id"]
        self.assertEqual(self.req("GET", "/pool/readiness")[1]["stage"], "draining")
        self.assertEqual(self.req("POST", "/pool/lease", {"action": "renew", "id": lid})[0], 200)
        self.assertEqual(self.req("POST", "/pool/lease", {"action": "release", "id": lid})[1]["released"], True)
        self.assertEqual(self.req("POST", "/pool/lease", {"action": "release", "id": lid})[0], 404)
        self.assertEqual(self.req("POST", "/pool/lease", {"action": "renew", "id": "nope"})[0], 404)

    def test_a_bad_lease_body_is_a_400(self):
        self.assertEqual(self.req("POST", "/pool/lease", {"action": "nuke"})[0], 400)
        self.assertEqual(self.req("POST", "/pool/lease", {"ttl_s": "soon"})[0], 400)

    def test_a_low_priority_turn_waits_while_a_lease_is_held(self):
        body = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4}
        lid = self.req("POST", "/pool/lease", {"ttl_s": 60})[1]["id"]
        code, out = self.req("POST", "/v1/chat/completions", body, {"x-pool-priority": "low"})
        self.assertEqual(code, 429)
        self.assertEqual(out["error"]["code"], "draining")
        self.assertEqual(self.req("POST", "/v1/chat/completions", body)[0], 200)     # foreground goes
        self.req("POST", "/pool/lease", {"action": "release", "id": lid})
        self.assertEqual(self.req("POST", "/v1/chat/completions", body, {"x-pool-priority": "low"})[0], 200)

    def test_unload_waits_for_a_lease_holder(self):
        # a lease makes POST /unload wait for the running turn instead of answering "busy" at once.  A turn
        # holding the FIFO (as a request being saved or decoded does) is what the wait waits for: the unload
        # answers busy while it runs and unloads once it ends, 1 s later and inside the lease.
        self.svc.engine.alive = lambda: True
        self.svc.engine.unload = lambda: "unloaded"
        lid = self.req("POST", "/pool/lease", {"ttl_s": 3})[1]["id"]
        self.svc.fifo.acquire()                       # the running turn
        threading.Timer(1.0, self.svc.fifo.release).start()
        t0 = time.monotonic()
        code, out = self.req("POST", "/unload")
        waited = time.monotonic() - t0
        self.assertEqual((code, out["status"]), (200, "unloaded"), out)
        self.assertGreaterEqual(waited, 0.9, "the unload waited for the running turn, not answered busy at once")
        self.assertLess(waited, 10, "and not for the lease's full default")
        self.req("POST", "/pool/lease", {"action": "release", "id": lid})


if __name__ == "__main__":
    unittest.main()
