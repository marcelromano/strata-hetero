"""serve/test_glimmer_empty_content.py - when does `content` come back empty from the served strata-glimmer? (/w64, CPU)

A fake engine speaks the GEN protocol and writes a scripted Muse reply (` to=self<|message|>..<|eom|> to=user<|message|>..<|eot|>`)
under the official chat template.  Each test names one way the answer channel can end up empty and pins what the server must do:

 * the reasoning budget (max_tokens) is spent inside `to=self`            -> content "" and finish_reason "length" (a truncation)
 * the model closes the turn inside `to=self` (`<|eot|>` with no answer)  -> content "" and finish_reason "stop"
 * the model writes no header at all                                       -> the whole reply is content
 * `reasoning_budget_tokens` caps the thinking                             -> the server wraps up and the answer arrives
 * a tool call, a second channel (`to=commentary`), a stop string, streaming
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
from serve import frontend  # noqa: E402
from serve.frontend import ChatTemplate  # noqa: E402
from serve.server import CTX_SLACK, ByteTokenizer, Service, StrataEngine, serve  # noqa: E402
from serve import glimmer_response_checks  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "serve/fixtures/glimmer-1.5-chat_template.jinja"
MSG, EOM, EOT = "<|message|>", "<|eom|>", "<|eot|>"
WRAP_UP = EOM + " to=user" + MSG


class MuseByteTokenizer(ByteTokenizer):
    """Byte tokenizer that keeps the Muse control tokens intact for the scripted engine."""
    SPECIALS = ["<|start|>", "<|eot|>", "<|end_of_text|>", MSG, EOM, "<|end|>"]


class GlimmerProc:
    """Minimal fake process used by the scripted Muse engine below."""
    def __init__(self, engine):
        self.engine = engine
        self.stdin = self
        self.sent = []

    def write(self, s):
        self.sent.append(s)

    def flush(self):
        pass

    def poll(self):
        return None

    def kill(self):
        pass

    def wait(self, timeout=None):
        return 0


class GlimmerEngine(StrataEngine):
    """Fake Glimmer engine state needed by the real HTTP service."""
    def __init__(self, model_path):
        super().__init__("strata-glimmer", ["--max-context", "4096"], lazy=True)
        self.max_context = 4096
        self.unloaded, self.ended = False, False
        self.lines = queue.Queue()
        self.info = {"engine": "strata-glimmer", "arch": "muse-glimmer", "vocab": "300", "batch_slots": "1"}
        self.batch = 0
        self.model_path = str(model_path)
        self.bad, self.gens, self.cache = [], [], []
        self.proc = GlimmerProc(self)

    def alive(self):
        return True

    def cached_prefix(self, ids):
        n = 0
        for a, b in zip(self.cache, ids):
            if a != b:
                break
            n += 1
        return n


class ScriptProc(GlimmerProc):
    """Answers every GEN with `engine.script(prompt_text)`, cut to max_new; a stop token ends it like the engine's own `stop`."""

    def write(self, s):
        self.sent.append(s)
        f = s.split()
        if not f or f[0] != "GEN":
            super().write(s)
            return
        n = int(f[1])
        ids = [int(x) for x in f[-1].split(",")]
        self.engine.gens.append(ids)
        text = self.engine.script(self.engine.tok.decode(ids))
        out = self.engine.tok.encode(text, parse_special=True)[:n]
        reason = "length"
        stop = self.engine.tok.encode(EOT, parse_special=True)[0]
        if stop in out:
            out = out[:out.index(stop) + 1]
            reason = "stop"
        self.engine.lines.put(f"PP {len(ids)} {len(ids)} 1.0 100.0\n")
        for t in out:
            self.engine.lines.put(f"T {t}\n")
        self.engine.lines.put(f"DONE {len(out)} {len(ids)} 1.0 1.0 {reason} 0 0 0\n")


class ScriptEngine(GlimmerEngine):
    def __init__(self, model_path):
        super().__init__(model_path)
        self.muse_engine = True
        self.tok = MuseByteTokenizer()
        self.proc = ScriptProc(self)
        self.reply = ""
        self.after_wrap = ""

    def script(self, prompt: str) -> str:
        return self.after_wrap if prompt.endswith(WRAP_UP) else self.reply


class EmptyContent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = tempfile.TemporaryDirectory()
        d = Path(cls.dir.name)
        model = d / "glimmer.gguf"
        model.write_bytes(b"GGUF" + b"\x01" * 4096)
        cls.engine = ScriptEngine(model)
        cls.svc = Service(cls.engine, cls.engine.tok, ChatTemplate(TEMPLATE))
        cls.svc.set_family("muse")
        cls.httpd = serve(cls.svc, port=0)
        cls.base = f"http://127.0.0.1:{cls.httpd.server_address[1]}"

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        cls.dir.cleanup()
        frontend.use_family(None)

    def post(self, body):
        r = urllib.request.Request(self.base + "/v1/chat/completions", data=json.dumps(body).encode(), method="POST",
                                   headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(r, timeout=20) as resp:
                return resp.status, resp.read().decode()
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode()

    def chat(self, reply, n=512, after_wrap="", **extra):
        self.engine.reply, self.engine.after_wrap = reply, after_wrap
        body = {"messages": [{"role": "user", "content": "Quanto é 17*23?"}], "max_tokens": n, "temperature": 0,
                "reasoning_effort": "low"}
        body.update(extra)
        st, raw = self.post(body)
        self.assertEqual(st, 200, raw)
        if body.get("stream"):
            return raw
        j = json.loads(raw)
        return j["choices"][0]["message"], j["choices"][0]["finish_reason"], j

    def sse(self, raw):
        """The streamed reply folded back: channels, tool calls, and finish_reason."""
        r, c, tools, fin = "", "", {}, None
        for line in raw.splitlines():
            if not line.startswith("data: ") or line.strip() == "data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"]
            if not ch:
                continue
            d = ch[0].get("delta") or {}
            r += d.get("reasoning_content") or ""
            c += d.get("content") or ""
            for tool in d.get("tool_calls") or []:
                index = tool.get("index", 0)
                call = tools.setdefault(index, {"name": "", "arguments": ""})
                function = tool.get("function") or {}
                call["name"] += function.get("name") or ""
                call["arguments"] += function.get("arguments") or ""
            fin = ch[0].get("finish_reason") or fin
        return r, c, [tools[i] for i in sorted(tools)], fin

    # ---- the cases ---------------------------------------------------------------------------------------------
    def test_both_channels(self):
        m, fin, _ = self.chat(f" to=self{MSG}pensa{EOM} to=user{MSG}391{EOT}")
        self.assertEqual((m["reasoning_content"], m["content"], fin), ("pensa", "391", "stop"))

    def test_budget_spent_inside_reasoning(self):
        m, fin, j = self.chat(f" to=self{MSG}" + "x" * 200 + f"{EOM} to=user{MSG}391{EOT}", n=40)
        self.assertEqual(m["content"], "")
        self.assertTrue(m["reasoning_content"])
        self.assertEqual(fin, "length")
        self.assertEqual(j["usage"]["completion_tokens"], 40)

    def test_turn_closed_inside_reasoning_has_no_answer(self):
        m, fin, _ = self.chat(f" to=self{MSG}so pensei{EOT}")
        self.assertEqual((m["reasoning_content"], m["content"], fin), ("so pensei", "", "stop"))

    def test_empty_answer_from_budget_is_distinct_from_unexpected_empty_turn(self):
        truncated, truncated_finish, truncated_response = self.chat(
            f" to=self{MSG}" + "x" * 200 + f"{EOM} to=user{MSG}391{EOT}", n=40)
        self.assertEqual(truncated["content"], "")
        self.assertEqual(truncated_finish, "length")
        self.assertEqual(truncated_response["usage"]["completion_tokens"], 40)

        empty, empty_finish, empty_response = self.chat(f" to=self{MSG}pensamento sem resposta{EOT}")
        self.assertEqual(empty["content"], "")
        self.assertEqual(empty_finish, "stop")
        self.assertGreater(empty_response["usage"]["completion_tokens"], 0)

        # Exercise the  probe signature too: both replies have empty answer
        # content, but length truncation and a normally closed turn remain distinct.
        budget_sig = glimmer_response_checks.signature(json.dumps(truncated_response))
        empty_sig = glimmer_response_checks.signature(json.dumps(empty_response))
        no_output_sig = glimmer_response_checks.signature(json.dumps({
            "choices": [{"message": {"reasoning_content": "", "content": ""}, "finish_reason": "stop"}],
            "usage": {"completion_tokens": 0},
        }))
        self.assertEqual(budget_sig["finish_reason"], "length")
        self.assertEqual(budget_sig["content"], "")
        self.assertTrue(glimmer_response_checks.nonempty(budget_sig))
        self.assertEqual(empty_sig["finish_reason"], "stop")
        self.assertEqual(empty_sig["content"], "")
        self.assertTrue(glimmer_response_checks.nonempty(empty_sig))
        self.assertNotEqual(budget_sig, empty_sig)
        self.assertFalse(glimmer_response_checks.nonempty(no_output_sig))

    def test_empty_reasoning_then_answer(self):
        m, _, _ = self.chat(f" to=self{MSG}{EOM} to=user{MSG}391{EOT}")
        self.assertEqual(m["content"], "391")

    def test_no_header_is_all_content(self):
        m, fin, _ = self.chat(f"391{EOT}")
        self.assertEqual((m.get("reasoning_content") or "", m["content"], fin), ("", "391", "stop"))

    def test_commentary_channel_is_content(self):
        m, _, _ = self.chat(f" to=self{MSG}r{EOM} to=commentary{MSG}vou calcular{EOM} to=user{MSG}391{EOT}")
        self.assertEqual(m["reasoning_content"], "r")
        self.assertIn("vou calcular", m["content"])
        self.assertIn("391", m["content"])

    def test_two_reasoning_channels_join(self):
        m, _, _ = self.chat(f" to=self{MSG}a{EOM} to=self{MSG}b{EOM} to=user{MSG}391{EOT}")
        self.assertEqual(m["reasoning_content"].replace("\n", ""), "ab")
        self.assertEqual(m["content"], "391")

    def test_reasoning_budget_wraps_up_and_the_answer_arrives(self):
        body = f" to=self{MSG}" + "x" * 200
        m, fin, _ = self.chat(body, n=400, after_wrap=f"391{EOT}", reasoning_budget_tokens=32)
        self.assertEqual(m["content"], "391")
        self.assertEqual(fin, "stop")
        self.assertTrue(m["reasoning_content"])

    def test_tool_call_has_no_content_and_finishes_tool_calls(self):
        tools = [{"type": "function", "function": {"name": "soma", "description": "soma",
                                                    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]
        reply = (f" to=self{MSG}preciso{EOM} to=soma{MSG}<atem:function_calls>\n"
                 f"<atem:invoke name=\"soma\"><atem:parameter name=\"a\">3</atem:parameter></atem:invoke>\n"
                 f"</atem:function_calls>{EOT}")
        m, fin, _ = self.chat(reply, tools=tools)
        self.assertEqual(fin, "tool_calls", m)
        self.assertEqual(m["tool_calls"][0]["function"]["name"], "soma")
        self.assertEqual(json.loads(m["tool_calls"][0]["function"]["arguments"]), {"a": 3})
        self.assertFalse(m.get("content"))

    def test_tools_declared_but_plain_answer(self):
        tools = [{"type": "function", "function": {"name": "soma", "description": "soma",
                                                    "parameters": {"type": "object", "properties": {}}}}]
        m, fin, _ = self.chat(f" to=self{MSG}r{EOM} to=user{MSG}391{EOT}", tools=tools)
        self.assertEqual((m["content"], fin), ("391", "stop"))

    def test_stop_string_in_answer(self):
        m, fin, _ = self.chat(f" to=self{MSG}r{EOM} to=user{MSG}391 FIM resto{EOT}", stop=["FIM"])
        self.assertEqual(m["content"].strip(), "391")
        self.assertEqual(fin, "stop")

    def test_stop_string_inside_reasoning_does_not_swallow_the_answer(self):
        # a stop word the model also writes while thinking must not end the turn before its answer
        m, fin, _ = self.chat(f" to=self{MSG}vou dizer FIM{EOM} to=user{MSG}391{EOT}", stop=["FIM"])
        self.assertEqual(m["content"].strip(), "391", (m, fin))

    def test_stream_matches_non_stream(self):
        reply = f" to=self{MSG}pensa{EOM} to=user{MSG}391{EOT}"
        r, c, _, fin = self.sse(self.chat(reply, stream=True))
        self.assertEqual((r, c, fin), ("pensa", "391", "stop"))

    def test_stream_budget_spent_inside_reasoning(self):
        reply = f" to=self{MSG}" + "x" * 200 + f"{EOM} to=user{MSG}391{EOT}"
        r, c, _, fin = self.sse(self.chat(reply, n=40, stream=True))
        self.assertTrue(r)
        self.assertEqual((c, fin), ("", "length"))

    def test_stream_tool_call(self):
        tools = [{"type": "function", "function": {"name": "soma", "description": "soma",
                                                    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}}}}}]
        reply = (f" to=self{MSG}p{EOM} to=soma{MSG}<atem:function_calls><atem:invoke name=\"soma\">"
                 f"<atem:parameter name=\"a\">3</atem:parameter></atem:invoke></atem:function_calls>{EOT}")
        reasoning, c, calls, fin = self.sse(self.chat(reply, tools=tools, stream=True))
        self.assertEqual((reasoning, fin, c.strip()), ("p", "tool_calls", ""))
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["name"], "soma")
        self.assertEqual(json.loads(calls[0]["arguments"]), {"a": 3})

    def test_effort_words_reach_the_prompt(self):
        for word, strength in (("low", 8), ("medium", 32), ("high", 256), ("xhigh", 512), ("none", 8)):
            self.chat(f" to=self{MSG}r{EOM} to=user{MSG}ok{EOT}", reasoning_effort=word)
            self.assertIn(f"Reasoning strength: {strength}.", self.engine.tok.decode(self.engine.gens[-1]), word)

    def test_default_budget_without_max_tokens(self):
        self.engine.reply, self.engine.after_wrap = f" to=self{MSG}r{EOM} to=user{MSG}391{EOT}", ""
        st, raw = self.post({"messages": [{"role": "user", "content": "oi"}], "temperature": 0})
        self.assertEqual(st, 200, raw)
        m = json.loads(raw)["choices"][0]["message"]
        self.assertEqual(m["content"], "391")
        self.assertIn(" 512.", self.engine.tok.decode(self.engine.gens[-1]))       # no effort word: xhigh
        self.assertEqual(int(self.engine.proc.sent[-1].split()[1]),
                         self.engine.max_context - CTX_SLACK - len(self.engine.gens[-1]))  # exact GEN max_new

    def test_max_completion_tokens_is_the_budget(self):
        self.engine.reply = f" to=self{MSG}" + "x" * 200 + f"{EOM} to=user{MSG}391{EOT}"
        st, raw = self.post({"messages": [{"role": "user", "content": "oi"}], "max_completion_tokens": 24, "temperature": 0})
        self.assertEqual(st, 200, raw)
        j = json.loads(raw)
        self.assertEqual((j["choices"][0]["finish_reason"], j["usage"]["completion_tokens"]), ("length", 24))

    def test_history_with_earlier_reasoning_and_answer(self):
        self.engine.reply = f" to=self{MSG}r2{EOM} to=user{MSG}segunda{EOT}"
        msgs = [{"role": "user", "content": "um"},
                {"role": "assistant", "content": "primeira", "reasoning_content": "r1"},
                {"role": "user", "content": "dois"}]
        st, raw = self.post({"messages": msgs, "max_tokens": 256, "temperature": 0, "reasoning_effort": "low"})
        self.assertEqual(st, 200, raw)
        self.assertEqual(json.loads(raw)["choices"][0]["message"]["content"], "segunda")
        prompt = self.engine.tok.decode(self.engine.gens[-1])
        self.assertIn("primeira", prompt)
        self.assertTrue(prompt.endswith("<|start|>assistant"))

    def test_responses_endpoint_carries_both_channels(self):
        self.engine.reply = f" to=self{MSG}pensa{EOM} to=user{MSG}391{EOT}"
        r = urllib.request.Request(self.base + "/v1/responses", method="POST", headers={"Content-Type": "application/json"},
                                   data=json.dumps({"input": "oi", "max_output_tokens": 256, "reasoning": {"effort": "low"}}).encode())
        with urllib.request.urlopen(r, timeout=20) as resp:
            self.assertEqual(resp.status, 200)
            j = json.loads(resp.read())
        self.assertEqual(j["status"], "completed")
        reasoning = [item for item in j["output"] if item["type"] == "reasoning"]
        messages = [item for item in j["output"] if item["type"] == "message"]
        self.assertEqual(len(reasoning), 1)
        self.assertEqual(len(messages), 1)
        self.assertEqual(reasoning[0]["content"][0]["type"], "reasoning_text")
        self.assertEqual(reasoning[0]["content"][0]["text"], "pensa")
        self.assertEqual(messages[0]["role"], "assistant")
        self.assertEqual(messages[0]["content"][0]["type"], "output_text")
        self.assertEqual(messages[0]["content"][0]["text"], "391")


if __name__ == "__main__":
    unittest.main()
