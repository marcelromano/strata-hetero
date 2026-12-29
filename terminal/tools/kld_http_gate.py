#!/usr/bin/env python3
"""Fail-closed HTTP/logprobs gate for comparing a reference and target server.

This module has no dependency on kernel gates. A minimal manifest has
``reference_url``, ``target_url``, ``reference_flags`` and ``target_flags``;
each flags object has ``ctx``, ``kv``, ``model``, ``temp`` and ``prompt``.
Run it with ``python terminal/tools/kld_http_gate.py --spec SPEC.json --out
record.json``. The prompt is compared but only its SHA-256 is persisted. The
request function receives the endpoint name and input mapping and returns a
decoded HTTP response body. Exceptions become a failed verdict, so a dead
reference server cannot accidentally pass the gate.
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import argparse
import urllib.error
import urllib.request
import socket
from pathlib import Path
from typing import Any, Callable, Mapping

REQUIRED_FLAGS = ("ctx", "kv", "model", "temp", "prompt")


def _canonical_bytes(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")


def _sha256(value: Any) -> str:
    return hashlib.sha256(_canonical_bytes(value)).hexdigest()


def process_failure(returncode: int | None = None, timed_out: bool = False,
                    crashed: bool = False) -> str | None:
    """Return a stable failure reason for a reference/target process result."""
    if timed_out:
        return "process_timeout"
    if crashed:
        return "process_crash"
    if returncode is not None and returncode != 0:
        return "process_exit_nonzero"
    return None


def http_completion_request(urls: Mapping[str, str], timeout: float = 30.0) -> Callable[[str, Mapping[str, Any]], Any]:
    """Build a stdlib HTTP client for OpenAI-compatible completion endpoints."""
    def request(endpoint: str, flags: Mapping[str, Any]) -> Any:
        payload = {"model": flags["model"], "prompt": flags["prompt"], "max_tokens": 1,
                   "temperature": flags["temp"], "logprobs": 5}
        req = urllib.request.Request(urls[endpoint].rstrip("/") + "/v1/completions",
                                     data=_canonical_bytes(payload),
                                     headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    return request


def _logprobs_error(body: Any) -> str | None:
    try:
        choices = body["choices"]
        if not isinstance(choices, list) or not choices:
            return "missing_choices"
        content = choices[0]["logprobs"]["content"]
        if not isinstance(content, list) or not content:
            return "missing_logprobs"
        for item in content:
            if not isinstance(item, dict) or not isinstance(item.get("token"), str):
                return "malformed_logprobs"
            value = item.get("logprob")
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                return "malformed_logprobs"
            try:
                if not math.isfinite(value):
                    return "malformed_logprobs"
            except OverflowError:
                return "malformed_logprobs"
    except (KeyError, IndexError, TypeError):
        return "missing_logprobs"
    return None


def _invalid_numeric_flags(flags: Mapping[str, Any]) -> list[str]:
    invalid = []
    for name, value in flags.items():
        if isinstance(value, bool):
            invalid.append(name)
        elif isinstance(value, (int, float)):
            try:
                if not math.isfinite(value):
                    invalid.append(name)
            except OverflowError:
                invalid.append(name)
    return invalid


def evaluate(reference_flags: Mapping[str, Any], target_flags: Mapping[str, Any],
             request: Callable[[str, Mapping[str, Any]], Any],
             process_results: Mapping[str, Mapping[str, Any]] | None = None) -> dict[str, Any]:
    """Run both endpoints and return a reproducible, fail-closed gate record."""
    missing = [name for name in REQUIRED_FLAGS
               if name not in reference_flags or name not in target_flags]
    all_flag_names = set(reference_flags) | set(target_flags)
    ordered_flag_names = [*REQUIRED_FLAGS, *sorted(all_flag_names - set(REQUIRED_FLAGS))]
    flag_differences = [name for name in ordered_flag_names if name in all_flag_names
                        if name not in reference_flags or name not in target_flags
                        or reference_flags[name] != target_flags[name]]
    invalid_numeric = {
        endpoint: _invalid_numeric_flags(flags)
        for endpoint, flags in (("reference", reference_flags), ("target", target_flags))
    }
    input_data = {"reference": dict(reference_flags), "target": dict(target_flags)}
    input_hashes = {
        name: {"prompt_sha256": _sha256(flags.get("prompt", "")),
              "flags_sha256": _sha256({key: value for key, value in flags.items() if key != "prompt"})}
        for name, flags in (("reference", reference_flags), ("target", target_flags))
    }
    record: dict[str, Any] = {
        "schema": "kld-http-gate/v1",
        "input_sha256": _sha256(input_data),
        "input_hashes": input_hashes,
        "flags": {name: {key: value for key, value in flags.items() if key != "prompt"}
                  for name, flags in (("reference", reference_flags), ("target", target_flags))},
        "kernel_gates": "not_run",
        "endpoints": {},
        "verdict": "fail",
        "reasons": [],
    }
    if missing:
        record["reasons"].append("missing_flags:" + ",".join(missing))
    if flag_differences:
        record["reasons"].append("flag_mismatch:" + ",".join(flag_differences))
    for endpoint, names in invalid_numeric.items():
        if names:
            record["reasons"].append(endpoint + ":invalid_numeric_flags:" + ",".join(names))

    input_invalid = bool(missing or flag_differences or any(invalid_numeric.values()))

    for endpoint, flags in (("reference", reference_flags), ("target", target_flags)):
        endpoint_record: dict[str, Any] = {"input_sha256": _sha256(dict(flags)),
                                           "prompt_sha256": _sha256(flags.get("prompt", ""))}
        status = (process_results or {}).get(endpoint, {})
        failure = process_failure(status.get("returncode"), status.get("timed_out", False),
                                  status.get("crashed", False))
        if input_invalid:
            endpoint_record["skipped"] = "invalid_input_flags"
        elif failure:
            endpoint_record["error"] = failure
        else:
            try:
                body = request(endpoint, flags)
            except (subprocess.TimeoutExpired, TimeoutError):
                endpoint_record["error"] = "process_timeout"
            except subprocess.CalledProcessError:
                endpoint_record["error"] = "process_exit_nonzero"
            except ProcessLookupError:
                endpoint_record["error"] = "process_crash"
            except urllib.error.URLError as exc:
                if isinstance(exc.reason, (TimeoutError, socket.timeout)):
                    endpoint_record["error"] = "process_timeout"
                else:
                    endpoint_record["error"] = "server_unavailable"
            except (ConnectionError, OSError):
                endpoint_record["error"] = "server_unavailable"
            except Exception as exc:  # requests may expose library-specific transport exceptions
                endpoint_record["error"] = "request_error:" + type(exc).__name__
            else:
                error = _logprobs_error(body)
                if error:
                    endpoint_record["error"] = error
                else:
                    endpoint_record["logprobs_count"] = len(body["choices"][0]["logprobs"]["content"])
                    endpoint_record["response_sha256"] = _sha256(body)
        record["endpoints"][endpoint] = endpoint_record
        if "error" in endpoint_record:
            record["reasons"].append(endpoint + ":" + endpoint_record["error"])

    if not record["reasons"]:
        record["verdict"] = "pass"
    return record


def write_record(path: str | Path, record: Mapping[str, Any]) -> None:
    """Write a complete record atomically, replacing only the requested file."""
    destination = Path(path)
    temporary = destination.with_name(destination.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(destination)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--spec", required=True, help="JSON with endpoint URLs and both flag mappings")
    parser.add_argument("--out", required=True, help="structured result JSON path")
    parser.add_argument("--timeout", type=float, default=30.0)
    args = parser.parse_args()
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    urls = {"reference": spec["reference_url"], "target": spec["target_url"]}
    record = evaluate(spec["reference_flags"], spec["target_flags"],
                      http_completion_request(urls, args.timeout), spec.get("process_results"))
    write_record(args.out, record)
    print(json.dumps({"verdict": record["verdict"], "reasons": record["reasons"],
                      "input_sha256": record["input_sha256"]}, sort_keys=True))
    return 0 if record["verdict"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
