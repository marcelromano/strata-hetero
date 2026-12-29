"""serve/test_log_hygiene.py - the log hygiene ported from the fork ( ): the text a reply ends with
inside a split character still reaches the client, a refused key leaves an attributable line that never prints
the key, and a log line is capped without breaking a character.

    python -m unittest serve.test_log_hygiene
"""
from __future__ import annotations

import http.client
import io
import json
import os
import threading
import unittest
import urllib.request
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from serve.frontend import ChatTemplate
from serve.server import (ByteTokenizer, Detokenizer, LogprobEntries, LPLines, MockEngine, Service, serve)
from serve.server_parts import loghygiene as LH

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ChatTemplate(ROOT / "serve" / "chat_template.jinja")


class Content(unittest.TestCase):
    def test_redaction_is_off_by_default_and_keeps_the_text(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_LOG_NO_CONTENT", None)
            self.assertFalse(LH.no_content())
            self.assertEqual(LH.redact("a prompt"), "a prompt")

    def test_redaction_on_gives_length_and_a_stable_hash(self):
        with mock.patch.dict(os.environ, {"STRATA_LOG_NO_CONTENT": "1"}):
            self.assertTrue(LH.no_content())
            self.assertEqual(LH.redact("café"), "<len=5 hash=%016x>" % LH.fnv1a64("café".encode()))
            self.assertEqual(LH.redact("café"), LH.redact("café"))          # the same text, the same line
            self.assertNotEqual(LH.redact("café"), LH.redact("cafe"))
            self.assertNotIn("café", LH.redact("café"))

    def test_redaction_opt_out(self):
        for off in ("0", "false", "off", "no", "NO"):
            with self.subTest(value=off), mock.patch.dict(os.environ, {"STRATA_LOG_NO_CONTENT": off}):
                self.assertEqual(LH.redact("kept"), "kept")


class LineCap(unittest.TestCase):
    def test_short_line_is_unchanged(self):
        self.assertEqual(LH.truncate_line("x" * 8192, 8192), "x" * 8192)
        self.assertEqual(LH.truncate_line("short", 8192), "short")

    def test_long_line_is_cut_with_the_marker(self):
        cut = LH.truncate_line("x" * 9000, 8192)
        self.assertLessEqual(len(cut.encode()), 8192)
        self.assertTrue(cut.startswith("x" * 100))
        self.assertIn("<truncated ", cut)
        dropped = int(cut.split("<truncated ")[1].split(" bytes>")[0])
        self.assertEqual(len(cut[: cut.index("\u2026")].encode()) + dropped, 9000)   # what was dropped is counted

    def test_never_splits_a_character(self):
        text = "é" * 9000                                    # 2 bytes each: an odd cut lands inside one
        for cap in (8192, 8191, 100, 33, 34):
            with self.subTest(cap=cap):
                cut = LH.truncate_line(text, cap)
                self.assertLessEqual(len(cut.encode()), cap)
                cut.encode("utf-8")                         # decodes: no half character
                self.assertNotIn("\ufffd", cut)

    def test_trailing_newlines_are_kept(self):
        cut = LH.truncate_line("y" * 9000 + "\n\n", 8192)
        self.assertLessEqual(len(cut.encode()), 8192)
        self.assertTrue(cut.endswith("\n\n"))

    def test_zero_or_unset_caps_nothing(self):
        self.assertEqual(LH.truncate_line("z" * 9000, 0), "z" * 9000)
        with mock.patch.dict(os.environ, {"STRATA_LOG_MAX_LINE_BYTES": "0"}):
            self.assertEqual(LH.truncate_line("z" * 9000), "z" * 9000)
        with mock.patch.dict(os.environ, {"STRATA_LOG_MAX_LINE_BYTES": "not a number"}):
            self.assertEqual(LH.max_line_bytes(), 0)
        with mock.patch.dict(os.environ, {"STRATA_LOG_MAX_LINE_BYTES": "100"}):
            self.assertLessEqual(len(LH.truncate_line("z" * 9000).encode()), 100)


class AuthLine(unittest.TestCase):
    def test_field_is_printable_and_bounded(self):
        self.assertEqual(LH.auth_log_field("plain"), "plain")
        self.assertEqual(LH.auth_log_field("a\nb\x00c\x7f"), "a?b?c?")
        long = LH.auth_log_field("q" * 500, 160)
        self.assertEqual(long, "q" * 160 + "...")

    def test_key_id_is_the_sha256_prefix_and_never_the_key(self):
        self.assertEqual(LH.api_key_id(""), "none")
        self.assertEqual(LH.api_key_id("s3cret"), LH.api_key_id("s3cret"))
        self.assertEqual(len(LH.api_key_id("s3cret")), 12)
        self.assertNotIn("s3cret", LH.api_key_id("s3cret"))
        self.assertNotEqual(LH.api_key_id("s3cret"), LH.api_key_id("s3creT"))

    def test_refused_line_names_the_request_and_the_key_id(self):
        line = LH.refused_key_line("POST", "/v1/chat/completions", "peer.example", "s3cret")
        self.assertIn("unauthorized: Invalid API Key", line)
        self.assertIn(f"key_sha256={LH.api_key_id('s3cret')}", line)
        self.assertIn("key_len=6", line)
        self.assertIn("POST /v1/chat/completions", line)
        self.assertIn("ip=peer.example", line)              # the peer, when the caller hands it over
        self.assertNotIn("s3cret", line)
        self.assertIn("key_sha256=none, key_len=0", LH.refused_key_line("GET", "/x", "p", ""))

    def test_no_peer_is_logged_by_default(self):
        # A1: the address of a client is not kept in the log unless STRATA_LOG_PEER turns it on
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("STRATA_LOG_PEER", None)
            self.assertFalse(LH.log_peer())
        with mock.patch.dict(os.environ, {"STRATA_LOG_PEER": "1"}):
            self.assertTrue(LH.log_peer())
        with mock.patch.dict(os.environ, {"STRATA_LOG_PEER": "0"}):
            self.assertFalse(LH.log_peer())
        # the line itself: no ip= field when the peer is not given
        line = LH.refused_key_line("POST", "/v1/x", "", "k")
        self.assertNotIn("ip=", line)
        self.assertIn("key_sha256=" + LH.api_key_id("k"), line)


class Flush(unittest.TestCase):
    """A reply that ends inside a character: the held bytes are not dropped."""

    class Tok(ByteTokenizer):
        def token_bytes(self, token):
            return bytes([token]) if token < 256 else super().token_bytes(token)

    def test_detokenizer_flushes_the_held_bytes_as_one_replacement(self):
        tok, d = self.Tok(), Detokenizer(self.Tok())
        self.assertEqual(d.push(ord("a")), "a")
        self.assertEqual(d.push(0xC3), "")                   # the first byte of "é"
        self.assertTrue(d.pending())
        self.assertEqual(d.flush(), "\ufffd")
        self.assertEqual(d.flush(), "")                      # nothing held anymore

    def test_a_complete_reply_flushes_nothing(self):
        tok = self.Tok()
        d = Detokenizer(tok)
        out = "".join(d.push(t) for t in tok.encode("café"))
        self.assertEqual((out, d.flush()), ("café", ""))

    def test_entries_flush_the_held_bytes(self):
        tok = self.Tok()
        svc = Service(MockEngine(tok, "x"), tok, TEMPLATE)
        lp = LogprobEntries(svc, (), threading.Event())
        lp.inc.decode(b"a")
        lp.inc.decode(b"\xc3")
        left = lp.flush()
        self.assertEqual([e["token"] for e in left], ["\ufffd"])
        # A7: an entry's logprob is a number for an OpenAI client, never None (0.0 when nothing precedes it)
        self.assertIsInstance(left[0]["logprob"], float)
        self.assertEqual(lp.flush(), [])

    def test_entries_flush_carries_the_last_token_logprob(self):
        tok = self.Tok()
        svc = Service(MockEngine(tok, "x"), tok, TEMPLATE)
        lp = LogprobEntries(svc, (), threading.Event())
        lp.last = {"logprob": -0.5, "top_logprobs": [{"token": "a", "logprob": -0.5, "bytes": [97]}]}
        lp.inc.decode(b"\xc3")
        left = lp.flush()
        self.assertEqual((left[0]["logprob"], left[0]["top_logprobs"]), (-0.5, lp.last["top_logprobs"]))


class OverHttp(unittest.TestCase):
    def setUp(self):
        self.tok = ByteTokenizer()
        self.svc = Service(MockEngine(self.tok, "ok"), self.tok, TEMPLATE)
        self.httpd = None

    def tearDown(self):
        if self.httpd:
            self.httpd.shutdown()
            self.httpd.server_close()

    def start(self, **attrs):
        for k, v in attrs.items():
            setattr(self.svc, k, v)
        self.httpd = serve(self.svc, port=0)
        self.port = self.httpd.server_address[1]

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        data = body if isinstance(body, (bytes, type(None))) else json.dumps(body).encode()
        out = io.StringIO()
        try:
            with redirect_stdout(out):
                c.request(method, path, body=data, headers=headers or {})
                r = c.getresponse()
                raw = r.read()
            return r.status, raw, out.getvalue()
        finally:
            c.close()

    def test_a_refused_key_leaves_no_key_in_the_log(self):
        self.start(api_key=["good-key-1", "good-key-2"])
        code, _, log = self.req("POST", "/v1/chat/completions",
                               {"model": "m", "messages": [{"role": "user", "content": "hi"}]},
                               {"Authorization": "Bearer wrong-key", "Content-Type": "application/json"})
        self.assertEqual(code, 401)
        self.assertIn("unauthorized: Invalid API Key", log)
        self.assertIn(f"key_sha256={LH.api_key_id('wrong-key')}", log)
        self.assertIn("key_len=9", log)
        self.assertNotIn("wrong-key", log)
        self.assertNotIn("good-key", log)
        # the right key is not logged either
        code, _, log = self.req("POST", "/v1/chat/completions",
                               {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4},
                               {"Authorization": "Bearer good-key-1", "Content-Type": "application/json"})
        self.assertEqual(code, 200)
        self.assertNotIn("good-key", log)
        self.assertNotIn("key_sha256", log)

    def test_a_reply_ending_inside_a_character_still_sends_it(self):
        # 'é' is two byte tokens; the second one never comes (the script ends), so the stream ends inside it
        self.svc.engine = MockEngine(self.tok, "")
        self.svc.engine.script = [ord("a"), 0xC3]
        self.start()
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}/v1/chat/completions",
                                     json.dumps({"model": "m", "messages": [{"role": "user", "content": "hi"}],
                                                 "max_tokens": 4,
                                                 "chat_template_kwargs": {"enable_thinking": False}}).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=30) as r:
            out = json.loads(r.read())
        self.assertEqual(out["choices"][0]["message"]["content"], "a\ufffd")
        # A7: the flushed text goes through _note as the reply's own text does (it used to bypass it): the
        # second token (0xC3) is counted and its text kept, not only the first one's
        self.assertEqual(self.svc.status.get("generated"), 2)
        self.assertEqual(self.svc.status.get("tail"), "\ufffd")


if __name__ == "__main__":
    unittest.main()
