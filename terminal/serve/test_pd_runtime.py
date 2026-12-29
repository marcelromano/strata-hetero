"""serve/test_pd_runtime.py - GET/POST /pd contract against the mock engine (CPU only)."""
from __future__ import annotations

import json
import sys
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import (ByteTokenizer, MockEngine, Service, pd_effective_cap, pd_floor_tokens,  # noqa: E402
                          pd_grid_divisor_at_most, serve)

ROOT = Path(__file__).resolve().parents[1]
CTX = 4096


class PdHelpers(unittest.TestCase):
    def test_floor_and_grid_rounding(self):
        self.assertEqual(pd_floor_tokens(2048), 512)
        self.assertEqual(pd_floor_tokens(512), 128)
        self.assertEqual(pd_floor_tokens(0), 1)
        self.assertEqual(pd_grid_divisor_at_most(2048, 600), 512)
        self.assertEqual(pd_effective_cap(0, False, 2048), 0)
        self.assertEqual(pd_effective_cap(600, False, 2048), 512)
        self.assertEqual(pd_effective_cap(5000, False, 2048), 4096)
        self.assertEqual(pd_effective_cap(600, True, 2048), 2048)


class PdHttp(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tok = ByteTokenizer()
        cls.engine = MockEngine(cls.tok, "ok", max_context=CTX)
        cls.svc = Service(cls.engine, cls.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()

    def request(self, method, path, body=None, headers=None):
        data = None if body is None else json.dumps(body).encode()
        hdr = {"Content-Type": "application/json", **(headers or {})}
        req = urllib.request.Request(self.base + path, data=data, headers=hdr, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            with e:
                return e.code, json.loads(e.read())

    def test_get_contract_and_null_itl(self):
        self.engine.pd_set(0)
        self.engine.pd_max_prompt_tok = 0
        self.svc.pd_itl.clear()
        code, doc = self.request("GET", "/pd")
        self.assertEqual(code, 200)
        for key in ("mode", "max_prompt_tok", "effective_prompt_cap", "n_batch", "n_ubatch", "boot_id",
                    "n_decoding", "n_prompting", "oldest_prompt_wait_ms", "itl_p50_ms", "itl_p99_ms",
                    "itl_samples", "itl_window_ms"):
            self.assertIn(key, doc)
        self.assertEqual(doc["mode"], "static")
        self.assertEqual(doc["n_batch"], 2048)
        self.assertEqual(doc["n_ubatch"], 2048)
        self.assertEqual(doc["max_prompt_tok"], 0)
        self.assertEqual(doc["effective_prompt_cap"], 0)
        self.assertTrue(doc["boot_id"])
        self.assertEqual(doc["itl_samples"], 0)
        self.assertIsNone(doc["itl_p50_ms"])
        self.assertIsNone(doc["itl_p99_ms"])
        self.assertIsNone(doc["itl_window_ms"])

    def test_post_valid_rounding_and_zero(self):
        code, doc = self.request("POST", "/pd", {"mode": "static", "share": 0.0, "max_prompt_tok": 600})
        self.assertEqual(code, 200)
        self.assertEqual(doc["max_prompt_tok"], 600)
        self.assertEqual(doc["effective_prompt_cap"], 512)
        code, doc = self.request("POST", "/pd", {"max_prompt_tok": 5000})
        self.assertEqual(code, 200)
        self.assertEqual(doc["effective_prompt_cap"], 4096)
        code, doc = self.request("POST", "/pd", {"max_prompt_tok": 0})
        self.assertEqual(code, 200)
        self.assertEqual(doc["max_prompt_tok"], 0)
        self.assertEqual(doc["effective_prompt_cap"], 0)

    def test_invalid_post_400_and_nothing_applied(self):
        code, _ = self.request("POST", "/pd", {"max_prompt_tok": 1000})
        self.assertEqual(code, 200)
        before = self.svc.engine.pd_status()
        bad = [
            {},
            {"max_prompt_tok": -1},
            {"max_prompt_tok": 1.5},
            {"max_prompt_tok": True},
            {"max_prompt_tok": "512"},
            {"max_prompt_tok": 511},                       # below floor (2048 grid -> 512)
            {"max_prompt_tok": 600, "mode": "dynamic"},
            {"max_prompt_tok": 600, "share": 0.5},
            {"max_prompt_tok": 600, "extra": 1},
        ]
        for body in bad:
            with self.subTest(body=body):
                code, _ = self.request("POST", "/pd", body)
                self.assertEqual(code, 400)
                self.assertEqual(self.svc.engine.pd_status(), before)

    def test_501_when_engine_disabled(self):
        old = self.engine.pd_supported
        self.engine.pd_supported = False
        try:
            self.assertEqual(self.request("GET", "/pd")[0], 501)
            self.assertEqual(self.request("POST", "/pd", {"max_prompt_tok": 1000})[0], 501)
        finally:
            self.engine.pd_supported = old

    def test_itl_sample_window(self):
        self.svc.pd_itl.clear()
        for v in (0.010, 0.020, 0.030):
            self.svc._pd_observe_itl(v)
        code, doc = self.request("GET", "/pd")
        self.assertEqual(code, 200)
        self.assertEqual(doc["itl_samples"], 3)
        self.assertEqual(doc["itl_p50_ms"], 20.0)
        self.assertEqual(doc["itl_p99_ms"], 30.0)
        self.assertEqual(doc["itl_window_ms"], 10000.0)

    def test_api_key_required(self):
        old = self.svc.api_key
        key = "pd" + "-test"
        setattr(self.svc, "api_key", key)
        try:
            self.assertEqual(self.request("GET", "/pd")[0], 401)
            self.assertEqual(self.request("POST", "/pd", {"max_prompt_tok": 1000})[0], 401)
            code, doc = self.request("GET", "/pd", headers={"Authorization": "Bearer " + key})
            self.assertEqual(code, 200)
            code, _ = self.request("POST", "/pd", {"max_prompt_tok": 1000}, headers={"x-api-key": key})
            self.assertEqual(code, 200)
        finally:
            setattr(self.svc, "api_key", old)


if __name__ == "__main__":
    unittest.main()
