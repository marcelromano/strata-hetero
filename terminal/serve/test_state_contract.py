"""serve/test_state_contract.py - /props and /slot-operations publish the same wire-state contract (/w47).

CPU only: a fake engine stands in for `strata --serve`, no GPU, no pack.  The contract is the one
`pool_proxy.state_contract.discover` reads; the pool's own validation is exercised separately in
workspace/out/strata-plano/troca-np1/test_state_contract_pool.py.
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
from serve.server import ByteTokenizer, Service, StrataEngine, child_env, serve, tokenizer_identity_digest  # noqa: E402
from serve.server_parts.slot_operations import (STATE_CONTRACT, build_state_contract,
                                                state_contract_from_info)  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


class FakeProc:
    def __init__(self):
        self.stdin = self

    def write(self, s):
        pass

    def flush(self):
        pass

    def poll(self):
        return None


class FakeEngine(StrataEngine):
    def __init__(self):
        super().__init__("strata", ["--max-context", "65536"], lazy=True)
        self.max_context = 65536
        self.unloaded = False
        self.lines = queue.Queue()
        self.proc = FakeProc()
        self.stopped = False
        self.ended = False
        self.session_file = lambda action, path, slot=None: {}


class StateContract(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        cls.engine = FakeEngine()
        cls.svc = Service(cls.engine, ByteTokenizer(), ChatTemplate(ROOT / "serve/chat_template.jinja"))
        cls.svc.slot_save_path = cls.dir.name
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.dir.cleanup()

    def setUp(self):
        self.svc.slot_save_path = self.dir.name
        self.svc.model_arch = None
        self.svc.engine.info.update({"handoff_state_format": "strata-strsess-v3-portable", "portable_layout": 1,
                                     "state_version": 3, "write_versions": 3, "read_versions": "1,2,3",
                                     "state_versions_aceitos": "1,2,3"})
        self.addCleanup(lambda: self.svc.engine.info.pop("handoff_state_format", None))

    def get(self, path):
        with urllib.request.urlopen(self.base + path, timeout=10) as r:
            return r.status, json.loads(r.read())

    def test_props_and_capability_publish_the_same_contract(self):
        st_props, props = self.get("/props")
        st_cap, cap = self.get("/slot-operations")
        self.assertEqual((st_props, st_cap), (200, 200))
        self.assertEqual(set(STATE_CONTRACT), {"contract", "family", "kv_layout", "state_version",
                                               "read_versions", "write_versions", "state_layout",
                                               "state_layout_descriptor", "handoff_state_format",
                                               "portable_layout", "kv_type", "layer_split",
                                               "state_versions_aceitos"})
        self.assertEqual(props.get("state_contract"), STATE_CONTRACT)
        self.assertEqual(cap.get("state_contract"), STATE_CONTRACT)
        # The pool refuses cross-engine handoff with the fork's wire state; no ss-<hex> is invented.
        self.assertNotEqual(STATE_CONTRACT["family"], "mainline-v1.0.0+fork")
        self.assertNotEqual(STATE_CONTRACT["kv_layout"], "upstream-v1.0.0-rotation")
        self.assertEqual(STATE_CONTRACT["state_layout"], "")
        self.assertEqual(STATE_CONTRACT["state_version"], 3)
        self.assertEqual(STATE_CONTRACT["read_versions"], [1, 2, 3])
        self.assertEqual(STATE_CONTRACT["write_versions"], [3])
        self.assertEqual(STATE_CONTRACT["handoff_state_format"], "strata-strsess-v3-portable")
        self.assertIs(STATE_CONTRACT["portable_layout"], True)
        self.assertEqual(STATE_CONTRACT["state_versions_aceitos"], [1, 2, 3])
        self.assertTrue(cap.get("engine_epoch"))

    def test_contract_follows_the_format_actually_written(self):
        legacy_v1 = {"handoff_state_format": "strata-strsess-v1", "portable_layout": 0, "state_version": 1,
                     "write_versions": 1, "read_versions": "1,2,3", "state_versions_aceitos": "1,2,3"}
        legacy_v2 = {"handoff_state_format": "strata-strsess-v2", "portable_layout": 0, "state_version": 2,
                     "write_versions": 2, "read_versions": "1,2,3", "state_versions_aceitos": "1,2,3"}
        for info, expected in ((("strata-strsess-v1", 1, 0), legacy_v1),
                               (("strata-strsess-v2", 2, 0), legacy_v2)):
            self.svc.engine.info.update(expected)
            _, props = self.get("/props")
            _, cap = self.get("/slot-operations")
            contract = props.get("state_contract")
            self.assertEqual(contract, cap.get("state_contract"))
            self.assertEqual(contract["state_version"], info[1])
            self.assertEqual(contract["write_versions"], [info[1]])
            self.assertEqual(contract["handoff_state_format"], info[0])
            self.assertIs(contract["portable_layout"], False)
        self.svc.engine.info.update({"handoff_state_format": "strata-strsess-v3-portable", "portable_layout": 1,
                                     "state_version": 3, "write_versions": 3})
        _, props = self.get("/props")
        self.assertEqual(props["state_contract"]["write_versions"], [3])
        self.assertIs(props["state_contract"]["portable_layout"], True)
        # an engine INFO line is parsed into the same contract
        parsed = {}
        for kv in ("INFO handoff_state_format=strata-strsess-v2 portable_layout=0 state_version=2 "
                   "write_versions=2 read_versions=1,2,3 state_versions_aceitos=1,2,3").split()[1:]:
            k, _, v = kv.partition("=")
            parsed[k] = int(v) if v.lstrip("-").isdigit() else v
        c2 = state_contract_from_info(parsed, "q4_0", "24")
        self.assertEqual((c2["state_version"], c2["write_versions"], c2["handoff_state_format"],
                          c2["portable_layout"]), (2, [2], "strata-strsess-v2", False))

    def test_tokenizer_identity_is_derived_from_the_effective_files(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)
            (p / "vocab.json").write_text('{"a": 0}', encoding="utf-8")
            (p / "merges.txt").write_text("a b\n", encoding="utf-8")
            (p / "token_type.json").write_text("[0]", encoding="utf-8")
            (p / "tokenizer.json").write_text('{"pre": "qwen35"}', encoding="utf-8")
            first = tokenizer_identity_digest(p)
            self.assertNotEqual(first, 0)
            self.assertEqual(child_env({"_session_tokenizer": f"{first:016x}"})["STRATA_SESSION_TOKENIZER"],
                             f"{first:016x}")
            (p / "vocab.json").write_text('{"a": 0, "b": 1}', encoding="utf-8")
            second = tokenizer_identity_digest(p)
            self.assertNotEqual(second, first, "the same weights with another tokenizer must get a different identity")

    def test_contract_is_a_fresh_copy_per_endpoint(self):
        a, b = build_state_contract(), build_state_contract()
        a["read_versions"].append(9)
        a["state_versions_aceitos"].append(9)
        a["family"] = "changed"
        self.assertEqual(b["read_versions"], [1, 2, 3])
        self.assertEqual(b["state_versions_aceitos"], [1, 2, 3])
        self.assertEqual(b["family"], STATE_CONTRACT["family"])
        self.assertEqual(build_state_contract("q4_0", "24")["kv_type"], "q4_0")
        self.assertEqual(build_state_contract("q4_0", "24")["layer_split"], "24")

    def test_disabled_slot_save_path_publishes_no_contract(self):
        self.svc.slot_save_path = None
        st_props, props = self.get("/props")
        self.assertEqual(st_props, 200)
        self.assertNotIn("state_contract", props)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self.get("/slot-operations")
        self.assertEqual(ctx.exception.code, 501)

    def test_hy4_flash_publishes_no_contract(self):
        self.svc.model_arch = "hy4-flash"
        _, props = self.get("/props")
        _, cap = self.get("/slot-operations")
        self.assertNotIn("state_contract", props)
        self.assertNotIn("state_contract", cap)

    def test_engine_without_session_file_publishes_no_contract(self):
        engine = self.svc.engine
        original = getattr(StrataEngine, "session_file", None)
        if hasattr(engine, "session_file"):
            del engine.session_file
        delattr(StrataEngine, "session_file")
        try:
            _, props = self.get("/props")
            _, cap = self.get("/slot-operations")
            self.assertNotIn("state_contract", props)
            self.assertNotIn("state_contract", cap)
        finally:
            StrataEngine.session_file = original
            engine.session_file = lambda action, path, slot=None: {}


if __name__ == "__main__":
    unittest.main()
