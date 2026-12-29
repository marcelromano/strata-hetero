"""CPU-only mixed-load coverage for runtime prefill/decode control (/pd)."""
from __future__ import annotations

import json
import sys
import threading
import unittest
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import ByteTokenizer, MockEngine, Service, serve  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
LOAD = ["same synthetic request one", "same synthetic request two", "same synthetic request three"]


class MixedLoadEngine(MockEngine):
    """Hold one decode and one prefill slot open so /pd transitions overlap live work."""

    def __init__(self, tok):
        super().__init__(tok, "ok", max_context=4096)
        self.batch = 2
        self.pd_grid = 2048
        self.slot_live = []
        self._state_lock = threading.Lock()
        self.release = threading.Event()
        self.decode_ready = threading.Event()
        self.prefill_ready = threading.Event()
        self.started = []
        self.completed = []

    def generate(self, ids, max_new, sampling, cancel, embeddings=None):
        with self._state_lock:
            request_id = len(self.started)
            self.started.append(request_id)
            state = "decoding" if request_id == 0 else "reading"
            self.slot_live.append({"state": state, "started": 1})
        (self.decode_ready if state == "decoding" else self.prefill_ready).set()
        if not self.release.wait(5):
            raise AssertionError("mixed synthetic load was not released")
        with self._state_lock:
            self.slot_live = [s for s in self.slot_live if s["state"] != state]
            self.completed.append(request_id)
        yield from super().generate(ids, max_new, sampling, cancel, embeddings)


class PdRuntimeMixedLoad(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.engine = MixedLoadEngine(self.tok)
        self.svc = Service(self.engine, self.tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
        self.httpd = serve(self.svc, port=0)
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = f"http://127.0.0.1:{self.httpd.server_address[1]}"

    def request(self, method, path, body=None):
        data = None if body is None else json.dumps(body).encode()
        req = urllib.request.Request(self.base + path, data=data,
                                     headers={"Content-Type": "application/json"}, method=method)
        try:
            with urllib.request.urlopen(req, timeout=10) as response:
                return response.status, json.loads(response.read())
        except urllib.error.HTTPError as error:
            with error:
                return error.code, json.loads(error.read())

    def completion(self, text):
        return self.request("POST", "/v1/chat/completions",
                            {"messages": [{"role": "user", "content": text}], "max_tokens": 8})

    def test_activation_deactivation_and_fraction_changes_keep_mixed_requests(self):
        self.addCleanup(self.engine.release.set)
        with ThreadPoolExecutor(max_workers=2) as pool:
            try:
                requests = [pool.submit(self.completion, f"mixed request {i}") for i in range(2)]
                self.assertTrue(self.engine.decode_ready.wait(5))
                self.assertTrue(self.engine.prefill_ready.wait(5))

                code, live = self.request("GET", "/pd")
                self.assertEqual(code, 200)
                self.assertEqual((live["n_decoding"], live["n_prompting"]), (1, 1))

                for max_prompt_tok, effective_cap in ((512, 512), (1024, 1024), (0, 0)):
                    # Enable, change the active cap, then disable. Both positive values are grid-aligned.
                    code, doc = self.request("POST", "/pd", {"max_prompt_tok": max_prompt_tok})
                    self.assertEqual(code, 200)
                    self.assertEqual(doc["max_prompt_tok"], max_prompt_tok)
                    self.assertEqual(doc["effective_prompt_cap"], effective_cap)
                    self.assertEqual((doc["n_decoding"], doc["n_prompting"]), (1, 1))

                def assert_invalid_preserves_cap(expected_cap):
                    previous = self.engine.pd_status()
                    self.assertEqual(previous["max_prompt_tok"], expected_cap)
                    self.assertEqual(previous["effective_prompt_cap"], expected_cap)
                    for bad in ({"max_prompt_tok": -1}, {"max_prompt_tok": 511},
                                {"max_prompt_tok": True}, {"max_prompt_tok": 512, "share": 0.5}):
                        code, _ = self.request("POST", "/pd", bad)
                        self.assertEqual(code, 400)
                        self.assertEqual(self.engine.pd_status(), previous)
                        code, live = self.request("GET", "/pd")
                        self.assertEqual(code, 200)
                        self.assertEqual((live["max_prompt_tok"], live["effective_prompt_cap"]),
                                         (expected_cap, expected_cap))
                        self.assertEqual((live["n_decoding"], live["n_prompting"]), (1, 1))

                # Invalid bodies must leave an active positive cap untouched.
                code, doc = self.request("POST", "/pd", {"max_prompt_tok": 1024})
                self.assertEqual(code, 200)
                self.assertEqual((doc["max_prompt_tok"], doc["effective_prompt_cap"]), (1024, 1024))
                assert_invalid_preserves_cap(1024)

                # Disabling is also preserved across invalid bodies.
                code, doc = self.request("POST", "/pd", {"max_prompt_tok": 0})
                self.assertEqual(code, 200)
                self.assertEqual((doc["max_prompt_tok"], doc["effective_prompt_cap"]), (0, 0))
                assert_invalid_preserves_cap(0)
            finally:
                self.engine.release.set()
            results = [future.result(timeout=10) for future in requests]

        self.assertEqual([status for status, _ in results], [200, 200])
        self.assertEqual(self.engine.started, [0, 1])
        self.assertEqual(sorted(self.engine.completed), [0, 1])
        self.assertEqual(self.engine.slot_live, [])

    def test_same_synthetic_load_records_deterministic_off_and_on_metrics(self):
        def run_arm(max_prompt_tok):
            tok = ByteTokenizer()
            engine = MockEngine(tok, "ok", max_context=4096)
            svc = Service(engine, tok, ChatTemplate(ROOT / "serve/chat_template.jinja"))
            httpd = serve(svc, port=0)
            base = f"http://127.0.0.1:{httpd.server_address[1]}"
            try:
                req = urllib.request.Request(base + "/pd", data=json.dumps(
                    {"max_prompt_tok": max_prompt_tok}).encode(),
                    headers={"Content-Type": "application/json"}, method="POST")
                with urllib.request.urlopen(req, timeout=10) as response:
                    self.assertEqual(response.status, 200)
                self.assertEqual(engine.pd_status()["max_prompt_tok"], max_prompt_tok)
                self.assertEqual(engine.pd_status()["effective_prompt_cap"], max_prompt_tok)
                with urllib.request.urlopen(base + "/pd", timeout=10) as response:
                    self.assertEqual(response.status, 200)
                    live = json.loads(response.read())
                self.assertEqual(live["max_prompt_tok"], max_prompt_tok)
                self.assertEqual(live["effective_prompt_cap"], max_prompt_tok)
                records = []
                for request_id, prompt in enumerate(LOAD):
                    body = json.dumps({"messages": [{"role": "user", "content": prompt}], "max_tokens": 8}).encode()
                    request = urllib.request.Request(base + "/v1/chat/completions", data=body,
                                                     headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(request, timeout=10) as response:
                        self.assertEqual(response.status, 200)
                        result = json.loads(response.read())
                    # A deterministic synthetic clock charges 0.25 ms per prompt token and 2 ms per output token.
                    # This exercises same-load accounting, not wall-clock engine performance.
                    latency_ms = len(engine.last_prompt) * 0.25 + len(engine.script) * 2.0
                    records.append({"request_id": request_id, "latency_ms": latency_ms,
                                    "output_tokens": len(engine.script), "response_id": result["id"]})
                duration_ms = sum(row["latency_ms"] for row in records)
                return {"arm": "off" if max_prompt_tok == 0 else "on", "requests": len(records),
                        "latency_ms": [row["latency_ms"] for row in records],
                        "throughput_tok_s": sum(row["output_tokens"] for row in records) * 1000 / duration_ms}
            finally:
                httpd.shutdown()
                httpd.server_close()

        off = run_arm(0)
        on = run_arm(512)
        self.assertEqual((off["arm"], on["arm"]), ("off", "on"))
        self.assertEqual(off["requests"], on["requests"])
        self.assertEqual(off["requests"], len(LOAD))
        self.assertEqual(off["latency_ms"], on["latency_ms"])
        self.assertEqual(off["throughput_tok_s"], on["throughput_tok_s"])
        self.assertTrue(all(value > 0 for value in off["latency_ms"]))
        self.assertGreater(off["throughput_tok_s"], 0)


if __name__ == "__main__":
    unittest.main()
