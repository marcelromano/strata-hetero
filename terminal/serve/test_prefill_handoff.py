"""CPU-only tests for token-ID prefill used by SAVE/RESTORE handoff."""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, Service, StrataEngine, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class PrefillEngine(StrataEngine):
    def __init__(self):
        super().__init__("strata", ["--max-context", "65536"], lazy=True)
        self.max_context = 65536
        self.unloaded = False
        self.ended = False
        self.model_path = "fixture.gguf"
        self.calls = []
        self.session = []
        self.proc = type("Proc", (), {"poll": lambda self: None})()

    def generate(self, ids, max_new, sampling, cancel, embeddings=None, prefill_only=False):
        self.calls.append((list(ids), max_new, bool(prefill_only), dict(sampling or {})))
        if prefill_only:
            if max_new != 0:
                raise AssertionError("prefill must not sample")
            self.session = list(ids[:-1])
            self.last = {"generated": 0, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 0.0,
                         "finish": "length", "reused": 0}
            yield None
            return
        self.last = {"generated": 1, "prompt_tokens": len(ids), "prompt_ms": 1.0, "decode_ms": 1.0,
                     "finish": "length", "reused": 0}
        yield 7


class PrefillHandoff(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.engine = PrefillEngine()
        self.svc = Service(self.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.svc.slot_save_path = self.tmp.name
        self.httpd = serve(self.svc, port=0)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def tearDown(self):
        self.httpd.shutdown()
        self.httpd.server_close()
        self.tmp.cleanup()

    def post(self, path, body):
        req = urllib.request.Request(self.base + path, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=30) as response:
                return response.status, json.loads(response.read() or b"{}")
        except urllib.error.HTTPError as error:
            return error.code, json.loads(error.read() or b"{}")

    def test_both_routes_prefill_same_ids_without_sampling(self):
        ids = [11, 22, 33, 44]
        status_a, raw = self.post("/completion", {"prompt": ids, "n_predict": 0, "cache_prompt": True})
        status_b, openai = self.post("/v1/completions", {"prompt": ids, "max_tokens": 0})
        self.assertEqual(status_a, 200, raw)
        self.assertEqual(status_b, 200, openai)
        self.assertEqual(raw["tokens_predicted"], 0)
        self.assertEqual(openai["usage"]["completion_tokens"], 0)
        self.assertEqual([call[0] for call in self.engine.calls], [ids, ids])
        self.assertTrue(all(call[1] == 0 and call[2] for call in self.engine.calls))
        self.assertEqual(self.engine.session, ids[:-1])

    def test_text_raw_completion_prefills_when_n_predict_zero(self):
        status, body = self.post("/completion", {"prompt": "oi", "n_predict": 0})
        self.assertEqual(status, 200, body)
        self.assertEqual(body["tokens_predicted"], 0)
        self.assertTrue(self.engine.calls[0][2])

    def test_invalid_requests_do_not_touch_engine(self):
        invalid = [
            ("/completion", {"prompt": [], "n_predict": 0}),
            ("/completion", {"prompt": [1, -1], "n_predict": 0}),
            ("/completion", {"prompt": [1, True], "n_predict": 0}),
            ("/completion", {"prompt": [1, 2], "n_predict": 3}),
            ("/completion", {"prompt": [1, 2], "n_predict": None}),
            ("/completion", {"prompt": [1, 2], "n_predict": False}),
            ("/completion", {"prompt": [1, 2], "n_predict": -1}),
            ("/completion", {"prompt": [1, 2], "n_predict": "0"}),
            ("/completion", {"prompt": [1, 2], "stream": True}),
            ("/completion", {"prompt": [1.5, 2], "n_predict": 0}),
            ("/completion", {"prompt": ["1", 2], "n_predict": 0}),
            ("/completion", {"prompt": [1], "n_predict": 0}),
            ("/completion", {"prompt": [1, 2], "n_predict": 0, "id_slot": 4}),
            ("/v1/completions", {"prompt": [1, 2], "max_tokens": 3}),
            ("/v1/completions", {"prompt": [1, 2], "max_tokens": None}),
        ]
        for path, body in invalid:
            with self.subTest(path=path, body=body):
                status, _ = self.post(path, body)
                self.assertEqual(status, 400)
                self.assertEqual(self.engine.calls, [])
                self.assertEqual(self.engine.session, [])

    def test_prefill_rejections_happen_before_loading_engine(self):
        for attr, value in (("batch", 2), ("dsv41_multi", 2)):
            with self.subTest(attr=attr):
                setattr(self.engine, attr, value)
                self.svc.ensure_loaded = lambda: self.fail("engine loaded before prefill capability check")
                status, body = self.post("/completion", {"prompt": [1, 2], "n_predict": 0})
                self.assertEqual(status, 400, body)
                self.assertEqual(self.engine.calls, [])
                self.assertEqual(self.engine.session, [])

    def test_prefill_rejects_prompt_over_context_before_generate(self):
        self.engine.max_context = 10
        status, body = self.post("/completion", {"prompt": list(range(4)), "n_predict": 0})
        self.assertEqual(status, 400, body)
        self.assertEqual(self.engine.calls, [])


if __name__ == "__main__":
    unittest.main()
