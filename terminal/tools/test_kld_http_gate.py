"""CPU-only unit tests for the reproducible HTTP quality gate."""
from __future__ import annotations

import json
import socket
import sys
import tempfile
import unittest
import urllib.error
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import kld_http_gate as gate  # noqa: E402


def flags(**overrides):
    result = {"ctx": 4096, "kv": "fp16", "model": "test-model", "temp": 0,
              "prompt": "CPU fixture prompt"}
    result.update(overrides)
    return result


def response():
    return {"choices": [{"logprobs": {"content": [{"token": "ok", "logprob": -0.25}]}}]}


class KLDHTTPGate(unittest.TestCase):
    def test_pass_records_hashes_and_kernel_independence(self):
        calls = []
        result = gate.evaluate(flags(), flags(), lambda endpoint, data: calls.append(endpoint) or response())
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(calls, ["reference", "target"])
        self.assertEqual(result["kernel_gates"], "not_run")
        self.assertEqual(len(result["input_sha256"]), 64)
        self.assertTrue(all(len(item["input_sha256"]) == 64 for item in result["endpoints"].values()))
        self.assertTrue(all(len(item["response_sha256"]) == 64 for item in result["endpoints"].values()))

    def test_reference_process_exit_timeout_and_crash_fail_closed(self):
        for status, reason in (({"returncode": 2}, "process_exit_nonzero"),
                               ({"timed_out": True}, "process_timeout"),
                               ({"crashed": True}, "process_crash")):
            with self.subTest(status=status):
                result = gate.evaluate(flags(), flags(), lambda endpoint, data: response(),
                                       {"reference": status})
                self.assertEqual(result["verdict"], "fail")
                self.assertIn("reference:" + reason, result["reasons"])
                self.assertNotIn("logprobs_count", result["endpoints"]["reference"])

    def test_target_process_failure_fails_closed(self):
        result = gate.evaluate(flags(), flags(), lambda endpoint, data: response(),
                               {"target": {"returncode": 3}})
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("target:process_exit_nonzero", result["reasons"])
        self.assertNotIn("logprobs_count", result["endpoints"]["target"])

    def test_reference_request_timeout_and_server_crash_fail_closed(self):
        def timeout(endpoint, data):
            if endpoint == "reference":
                raise TimeoutError("bounded fixture timeout")
            return response()
        result = gate.evaluate(flags(), flags(), timeout)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("reference:process_timeout", result["reasons"])

        def crash(endpoint, data):
            if endpoint == "reference":
                raise ProcessLookupError("fixture process gone")
            return response()
        result = gate.evaluate(flags(), flags(), crash)
        self.assertIn("reference:process_crash", result["reasons"])

    def test_missing_or_malformed_logprobs_fail_closed(self):
        cases = ({"choices": [{"text": "no scores"}]},
                 {"choices": [{"logprobs": {"content": []}}]},
                 {"choices": [{"logprobs": {"content": [{"token": 4, "logprob": -0.1}]}}]},
                 {"choices": [{"logprobs": {"content": [{"token": "x", "logprob": float("nan")} ]}}]},
                 {"choices": [{"logprobs": {"content": [{"token": "x", "logprob": True}]}}]},
                 {"choices": [{"logprobs": {"content": [{"token": "x", "logprob": float("inf")}]}}]})
        for body in cases:
            with self.subTest(body=body):
                result = gate.evaluate(flags(), flags(), lambda endpoint, data: body)
                self.assertEqual(result["verdict"], "fail")
                self.assertTrue(any("logprobs" in reason for reason in result["reasons"]))

    def test_flag_and_prompt_divergence_is_recorded(self):
        result = gate.evaluate(flags(), flags(ctx=8192, kv="q8", model="other", temp=0.2,
                                               prompt="different prompt"),
                               lambda endpoint, data: response())
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("flag_mismatch:ctx,kv,model,temp,prompt", result["reasons"])
        self.assertNotIn("prompt", result["flags"]["reference"])
        self.assertEqual(len(result["input_hashes"]["reference"]["prompt_sha256"]), 64)

    def test_extra_flag_divergence_fails_without_http_requests(self):
        calls = []
        result = gate.evaluate(flags(seed=42), flags(seed=99),
                               lambda endpoint, data: calls.append(endpoint) or response())
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("flag_mismatch:seed", result["reasons"])
        self.assertEqual(calls, [])

        result = gate.evaluate(flags(top_p=0.9), flags(),
                               lambda endpoint, data: calls.append(endpoint) or response())
        self.assertIn("flag_mismatch:top_p", result["reasons"])
        self.assertEqual(calls, [])

    def test_missing_required_flag_skips_both_http_requests(self):
        calls = []
        reference = flags()
        del reference["ctx"]
        result = gate.evaluate(reference, flags(),
                               lambda endpoint, data: calls.append(endpoint) or response())
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("missing_flags:ctx", result["reasons"])
        self.assertEqual(calls, [])
        self.assertTrue(all("skipped" in item for item in result["endpoints"].values()))

    def test_boolean_and_nonfinite_numeric_flags_are_rejected(self):
        for overrides, expected in (({"ctx": True}, "ctx"),
                                    ({"temp": float("inf")}, "temp"),
                                    ({"seed": float("nan")}, "seed")):
            with self.subTest(overrides=overrides):
                calls = []
                result = gate.evaluate(flags(**overrides), flags(),
                                       lambda endpoint, data: calls.append(endpoint) or response())
                self.assertEqual(result["verdict"], "fail")
                self.assertTrue(any("invalid_numeric_flags:" + expected in reason
                                    for reason in result["reasons"]))
                self.assertEqual(calls, [])

    def test_url_error_wrapping_timeout_is_classified_as_timeout(self):
        def timeout(endpoint, data):
            if endpoint == "target":
                raise urllib.error.URLError(socket.timeout("fixture timeout"))
            return response()

        result = gate.evaluate(flags(), flags(), timeout)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("target:process_timeout", result["reasons"])

    def test_record_is_json_and_written_atomically(self):
        result = gate.evaluate(flags(), flags(), lambda endpoint, data: response())
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "record.json"
            gate.write_record(path, result)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)
            self.assertFalse(path.with_name("record.json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
